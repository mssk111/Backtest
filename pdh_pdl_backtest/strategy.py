"""PDH / PDL sweep strategy on 15-minute OHLCV bars.

The module is deliberately dependency-light so it can be imported directly from
a notebook.  It never uses a day's completed values to trade that same day.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


CI_METHODS = {"mean_se", "percentile"}

# Live-trading assumptions.  They are module constants and are also copied into
# every trade/metric row so a CSV remains auditable after settings change.
SLIPPAGE_OPEN_BPS = 15
SLIPPAGE_STD_BPS = 10
TARGET_PENETRATION_TICKS = 0.01
BORROW_RATE_ANNUAL = 0.015
MAX_HOLDING_DAYS = 5
EARNINGS_BLACKOUT_DAYS = 2
MAX_LEVERAGE = 2.0


@dataclass
class StrategyConfig:
    ci_window: int = 20
    ci_method: Literal["mean_se", "percentile"] = "mean_se"
    allow_overnight_hold: bool = True
    commission_pct: float = 0.0005
    initial_capital: float = 100_000.0
    regular_session_only: bool = True
    session_start: str = "09:30"
    session_end: str = "16:00"
    bearish_includes_doji: bool = True
    pdh_touch_uses_ci: bool = False
    min_commission: float = 9.0
    slippage_open_bps: float = SLIPPAGE_OPEN_BPS
    slippage_std_bps: float = SLIPPAGE_STD_BPS
    target_penetration_ticks: float = TARGET_PENETRATION_TICKS
    borrow_rate_annual: float = BORROW_RATE_ANNUAL
    max_holding_days: int = MAX_HOLDING_DAYS
    earnings_blackout_days: int = EARNINGS_BLACKOUT_DAYS
    max_leverage: float = MAX_LEVERAGE
    initial_margin_pct: float = 0.50
    min_short_daily_volume: float = 1_000_000.0

    def __post_init__(self) -> None:
        if self.ci_method not in CI_METHODS:
            raise ValueError(f"ci_method must be one of {sorted(CI_METHODS)}")
        if self.ci_window < 2:
            raise ValueError("ci_window must be at least 2")
        if self.max_leverage > 1 / self.initial_margin_pct:
            raise ValueError("max_leverage cannot exceed the configured initial-margin limit")


def load_bars(path: str | Path, timezone: str = "America/New_York") -> pd.DataFrame:
    """Load CSV or Parquet bars with Datetime/Open/High/Low/Close columns."""
    path = Path(path)
    frame = pd.read_parquet(path) if path.suffix.lower() in {".parquet", ".pq"} else pd.read_csv(path)
    datetime_col = next((c for c in frame.columns if c.lower() in {"datetime", "timestamp", "date", "time"}), None)
    if datetime_col is None:
        raise ValueError("Input file needs a Datetime, Timestamp, Date, or Time column.")
    frame = frame.rename(columns={datetime_col: "Datetime"})
    frame["Datetime"] = pd.to_datetime(frame["Datetime"], utc=True)
    frame["Datetime"] = frame["Datetime"].dt.tz_convert(timezone)
    return normalise_bars(frame.set_index("Datetime"))


def download_yahoo_15m(
    ticker: str, period: str = "60d", timezone: str = "America/New_York"
) -> pd.DataFrame:
    """Download Yahoo 15-minute data. Yahoo generally limits intraday history to ~60 days."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("Install yfinance first: pip install yfinance") from exc
    bars = yf.download(ticker, period=period, interval="15m", auto_adjust=False, progress=False)
    if bars.empty:
        raise ValueError(f"Yahoo Finance returned no 15-minute bars for {ticker!r}.")
    # yfinance may return a MultiIndex even for a single ticker.
    if isinstance(bars.columns, pd.MultiIndex):
        bars.columns = bars.columns.get_level_values(0)
    if bars.index.tz is None:
        bars.index = bars.index.tz_localize("UTC")
    bars.index = bars.index.tz_convert(timezone)
    return normalise_bars(bars)


def download_yahoo_events(ticker: str) -> tuple[list[pd.Timestamp], pd.Series]:
    """Return Yahoo earnings-date records and ex-dividend cash amounts.

    Yahoo does not guarantee a complete historical *scheduled* earnings
    calendar. Empty/failed event data therefore means no earnings blackout is
    applied; callers should preserve this limitation in their research notes.
    """
    import yfinance as yf

    instrument = yf.Ticker(ticker)
    try:
        earnings_frame = instrument.get_earnings_dates(limit=24)
        earnings = list(pd.to_datetime(earnings_frame.index)) if earnings_frame is not None else []
    except Exception:
        earnings = []
    try:
        dividends = instrument.dividends
        dividends.index = pd.to_datetime(dividends.index)
    except Exception:
        dividends = pd.Series(dtype=float)
    return earnings, dividends


def normalise_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Validate, standardise names, sort, and drop malformed OHLC rows."""
    rename = {c: str(c).title() for c in bars.columns}
    bars = bars.rename(columns=rename).copy()
    required = ["Open", "High", "Low", "Close"]
    missing = set(required).difference(bars.columns)
    if missing:
        raise ValueError(f"Missing required OHLC columns: {sorted(missing)}")
    if not isinstance(bars.index, pd.DatetimeIndex):
        raise ValueError("Bars must use a DatetimeIndex.")
    if bars.index.tz is None:
        raise ValueError("Bars must have timezone-aware timestamps.")
    bars = bars.loc[:, [c for c in [*required, "Volume"] if c in bars.columns]]
    return bars.sort_index().dropna(subset=required).loc[lambda x: x["High"] >= x["Low"]]


def prepare_levels(bars: pd.DataFrame, config: StrategyConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach no-look-ahead daily levels/CI to bars and return daily diagnostics.

    Daily sweep samples are the *first* respective sweep bar extrema.  Today's
    rows receive confidence bands made from observations dated strictly before
    today, including only historical days on which that sweep happened.
    """
    bars = normalise_bars(bars)
    if config.regular_session_only:
        bars = bars.between_time(config.session_start, config.session_end, inclusive="left")
    if bars.empty:
        raise ValueError("No bars remain after session filtering.")
    work = bars.copy()
    work["trade_date"] = work.index.date
    # The strategy considers an entry setup only from this opening M15 bar.
    # (With the default session, bar 1 is 09:30–09:45 America/New_York.)
    work["bar_in_session"] = work.groupby("trade_date").cumcount() + 1
    aggregation = {"day_high": ("High", "max"), "day_low": ("Low", "min")}
    if "Volume" in work:
        aggregation["day_volume"] = ("Volume", "sum")
    daily_ohlc = work.groupby("trade_date").agg(**aggregation)
    daily = daily_ohlc.copy()
    daily["pdh"] = daily["day_high"].shift(1)
    daily["pdl"] = daily["day_low"].shift(1)
    daily["prior_day_volume"] = daily["day_volume"].shift(1) if "day_volume" in daily else np.nan

    sweep_high, sweep_low = [], []
    for day, group in work.groupby("trade_date", sort=True):
        pdh, pdl = daily.loc[day, ["pdh", "pdl"]]
        up = group.loc[group["High"] > pdh, "High"] if pd.notna(pdh) else pd.Series(dtype=float)
        down = group.loc[group["Low"] < pdl, "Low"] if pd.notna(pdl) else pd.Series(dtype=float)
        sweep_high.append(up.iloc[0] if not up.empty else np.nan)
        sweep_low.append(down.iloc[0] if not down.empty else np.nan)
    daily["sweep_pdh"] = sweep_high
    daily["sweep_pdl"] = sweep_low
    daily["swept_pdh"] = daily["sweep_pdh"].notna()
    daily["swept_pdl"] = daily["sweep_pdl"].notna()

    # CI samples shifted one day: all values available to date D come from <= D-1.
    # PDH/PDL available at the start of D are D-1's high/low, so their CI is
    # calculated from completed daily highs/lows and then shifted to D. Sweeps
    # occur during their labelled day, so the same one-day shift is sufficient.
    ci_samples = {"pdh": "day_high", "pdl": "day_low", "sweep_pdh": "sweep_pdh", "sweep_pdl": "sweep_pdl"}
    for field, sample_field in ci_samples.items():
        low, high = _historical_ci(daily[sample_field], config.ci_window, config.ci_method)
        daily[f"{field}_ci_low"] = low.shift(1)
        daily[f"{field}_ci_high"] = high.shift(1)

    daily.index.name = "trade_date"
    merge_cols = [c for c in daily.columns if c not in {"day_high", "day_low", "day_volume"}]
    annotated = work.join(daily[merge_cols], on="trade_date").drop(columns="trade_date")
    return annotated, daily


def _historical_ci(values: pd.Series, window: int, method: str) -> tuple[pd.Series, pd.Series]:
    """CI calculated through each row; caller shifts it before trading."""
    sample = values.rolling(window=window, min_periods=2)
    if method == "percentile":
        return sample.quantile(0.025), sample.quantile(0.975)
    mean, count, std = sample.mean(), sample.count(), sample.std(ddof=1)
    margin = 1.96 * std / np.sqrt(count)
    return mean - margin, mean + margin


def run_backtest(bars: pd.DataFrame, config: StrategyConfig = StrategyConfig(), earnings_dates=None, dividends=None) -> dict[str, pd.DataFrame | dict]:
    """Run a single-symbol, no-look-ahead backtest with live-fill assumptions.

    `earnings_dates` is an iterable of announcement dates and `dividends` is a
    Series/dict indexed by ex-dividend date. Supplying them is optional but
    recommended for historical research.
    """
    bars, daily = prepare_levels(bars, config)
    earnings = {pd.Timestamp(value).date() for value in (earnings_dates or [])}
    dividend_series = pd.Series(dividends, dtype=float) if dividends is not None else pd.Series(dtype=float)
    dividend_series.index = pd.to_datetime(dividend_series.index).date if not dividend_series.empty else dividend_series.index
    dates = list(daily.index)
    records, equity_rows = [], []
    rejected = {"earnings_blackout": 0, "margin": 0, "short_locate": 0, "no_opening_setup": 0}
    capital, position, pending = config.initial_capital, None, None

    for timestamp, bar in bars.iterrows():
        day = timestamp.date()
        # An order generated by the completed 09:30–09:45 candle executes at
        # the 09:45 open, never at a candle close.
        if pending is not None and timestamp == pending["entry_time"]:
            if _in_earnings_blackout(day, dates, earnings, config.earnings_blackout_days):
                rejected["earnings_blackout"] += 1
            elif pending["side"] == "SHORT" and config.min_short_daily_volume > 0 and (pd.isna(bar.get("prior_day_volume", np.nan)) or bar.get("prior_day_volume", 0) < config.min_short_daily_volume):
                rejected["short_locate"] += 1
            else:
                target = float(bar["pdl_ci_high"] if pending["side"] == "LONG" else bar["pdh_ci_low"])
                maximum_notional = min(capital * config.max_leverage, capital / config.initial_margin_pct)
                if not np.isfinite(target) or maximum_notional <= 0:
                    rejected["margin"] += 1
                else:
                    position = _open_position(
                        timestamp, pending["side"], pending["scenario"], pending["signal_time"],
                        float(bar["Open"]), target, capital, config,
                        short_locate_eligible=pending["side"] != "SHORT" or bar.get("prior_day_volume", 0) >= config.min_short_daily_volume,
                    )
            pending = None

        if position is not None:
            target = position["cover_target"]
            target_hit = (position["side"] == "LONG" and bar["High"] > target + config.target_penetration_ticks) or (position["side"] == "SHORT" and bar["Low"] < target - config.target_penetration_ticks)
            trading_days = _trading_days_held(position["entry_time"].date(), day, dates)
            position["trading_days_held"] = trading_days
            if target_hit:
                # A limit target gets the actual opening price if price gaps
                # through it; otherwise it fills at the limit. Exact touches
                # never fill because `target_hit` requires one-tick penetration.
                if position["side"] == "LONG" and bar["Open"] > target:
                    target_fill = float(bar["Open"])
                elif position["side"] == "SHORT" and bar["Open"] < target:
                    target_fill = float(bar["Open"])
                else:
                    target_fill = target
                capital = _close_position(position, timestamp, target_fill, "cover_target", config, records, dividend_series)
                position = None
            elif trading_days >= config.max_holding_days and bar["bar_in_session"] == 26:
                capital = _close_position(position, timestamp, float(bar["Close"]), "max_hold_5d", config, records, dividend_series)
                position = None

        # Only the opening bar can generate a new signal, after any exit logic.
        if position is None and bar["bar_in_session"] == 1 and pending is None:
            pdl_touch = pd.notna(bar["pdl_ci_low"]) and bar["Low"] <= bar["pdl_ci_high"] and bar["High"] >= bar["pdl_ci_low"]
            pdh_touch = (pd.notna(bar["pdh_ci_low"]) and bar["Low"] <= bar["pdh_ci_high"] and bar["High"] >= bar["pdh_ci_low"]) if config.pdh_touch_uses_ci else pd.notna(bar["pdh"]) and bar["High"] >= bar["pdh"]
            bullish, bearish = bar["Close"] > bar["Open"], bar["Close"] <= bar["Open"] if config.bearish_includes_doji else bar["Close"] < bar["Open"]
            if pdl_touch and bullish:
                pending = {"side": "LONG", "scenario": "PDL_opening_bar_bullish", "signal_time": timestamp, "entry_time": timestamp + pd.Timedelta(minutes=15)}
            elif pdh_touch and bearish:
                pending = {"side": "SHORT", "scenario": "PDH_opening_bar_bearish", "signal_time": timestamp, "entry_time": timestamp + pd.Timedelta(minutes=15)}
            else:
                rejected["no_opening_setup"] += 1

        equity_rows.append(_equity_row(timestamp, position, float(bar["Close"]), capital, config))

    if position is not None:
        last_time, last_bar = bars.index[-1], bars.iloc[-1]
        capital = _close_position(position, last_time, float(last_bar["Close"]), "end_of_test", config, records, dividend_series)
        equity_rows[-1] = {"time": last_time, "equity": capital}
        position = None
    columns = ["signal_time", "entry_time", "exit_time", "side", "scenario", "entry_price", "cover_target", "exit_price", "exit_reason", "holding_bars", "trading_days_held", "entry_notional", "margin_required", "available_buying_power", "short_locate_eligible", "gross_pnl", "commission_entry", "commission_exit", "borrow_fee", "dividend_debit", "pnl", "return_pct", "entry_slippage_bps", "exit_slippage_bps", "target_penetration_ticks", "borrow_rate_annual", "max_leverage"]
    trades = pd.DataFrame(records, columns=columns)
    equity = pd.DataFrame(equity_rows).drop_duplicates("time", keep="last").set_index("time")
    metrics = performance_summary(trades, daily, rejected, config, equity["equity"])
    return {"bars": bars, "daily": daily, "trades": trades, "equity": equity, "metrics": metrics, "open_position": position}


def _open_position(time, side, scenario, signal_time, raw_open, target, capital, config, short_locate_eligible):
    slip = config.slippage_open_bps / 10_000
    price = raw_open * (1 + slip if side == "LONG" else 1 - slip)
    available_buying_power = min(capital * config.max_leverage, capital / config.initial_margin_pct)
    # The strategy requests a 1.0x all-cash allocation. This still enforces
    # Reg-T constraints and would scale down if constraints are tightened.
    notional = min(capital, available_buying_power)
    return {"signal_time": signal_time, "entry_time": time, "side": side, "scenario": scenario, "entry_price": price, "cover_target": target, "quantity": notional / price, "allocated_capital": capital, "entry_notional": notional, "margin_required": notional * config.initial_margin_pct, "available_buying_power": available_buying_power, "short_locate_eligible": bool(short_locate_eligible), "entry_slippage_bps": config.slippage_open_bps}


def _close_position(pos, time, raw_price, reason, config, records, dividends):
    side, q = pos["side"], pos["quantity"]
    # Targets are limit fills; all market/time exits use adverse spread. The
    # first possible post-entry exit at 10:00 ET gets the elevated open cost.
    elevated_open_exit = time.hour == 10 and time.minute == 0
    exit_slip = 0.0 if reason == "cover_target" else (config.slippage_open_bps if elevated_open_exit else config.slippage_std_bps) / 10_000
    exit_price = raw_price * (1 - exit_slip if side == "LONG" else 1 + exit_slip)
    gross = (exit_price - pos["entry_price"]) * q if side == "LONG" else (pos["entry_price"] - exit_price) * q
    entry_fee, exit_fee = max(q * pos["entry_price"] * config.commission_pct, config.min_commission), max(q * exit_price * config.commission_pct, config.min_commission)
    calendar_days = max((time.date() - pos["entry_time"].date()).days, 0)
    borrow_fee = q * pos["entry_price"] * config.borrow_rate_annual * calendar_days / 365 if side == "SHORT" else 0.0
    dividend_debit = 0.0
    if side == "SHORT" and not dividends.empty:
        paid = dividends[(dividends.index > pos["entry_time"].date()) & (dividends.index <= time.date())]
        dividend_debit = q * paid.sum()
    pnl = gross - entry_fee - exit_fee - borrow_fee - dividend_debit
    record = {**{k: pos[k] for k in ["signal_time", "entry_time", "side", "scenario", "entry_price", "cover_target", "entry_slippage_bps", "entry_notional", "margin_required", "available_buying_power", "short_locate_eligible"]}, "exit_time": time, "exit_price": exit_price, "exit_reason": reason, "holding_bars": int((time - pos["entry_time"]) / pd.Timedelta(minutes=15)), "trading_days_held": pos.get("trading_days_held", 1), "gross_pnl": gross, "commission_entry": entry_fee, "commission_exit": exit_fee, "borrow_fee": borrow_fee, "dividend_debit": dividend_debit, "pnl": pnl, "return_pct": pnl / pos["allocated_capital"], "exit_slippage_bps": exit_slip * 10_000, "target_penetration_ticks": config.target_penetration_ticks, "borrow_rate_annual": config.borrow_rate_annual, "max_leverage": config.max_leverage}
    records.append(record)
    return pos["allocated_capital"] + pnl


def _equity_row(time, pos, mark, capital, config):
    if pos is None:
        return {"time": time, "equity": capital}
    gross = (mark - pos["entry_price"]) * pos["quantity"] if pos["side"] == "LONG" else (pos["entry_price"] - mark) * pos["quantity"]
    borrow = pos["quantity"] * pos["entry_price"] * config.borrow_rate_annual * max((time.date() - pos["entry_time"].date()).days, 0) / 365 if pos["side"] == "SHORT" else 0
    return {"time": time, "equity": capital + gross - borrow}


def _trading_days_held(entry_day, current_day, dates):
    return sum(entry_day <= day <= current_day for day in dates)


def _in_earnings_blackout(day, dates, earnings, blackout_days):
    for earnings_day in earnings:
        prior = [date for date in dates if date < earnings_day]
        if day in prior[-blackout_days:]:
            return True
    return False


def performance_summary(trades, daily, rejected, config, equity_curve) -> dict:
    assumptions = {"slippage_open_bps": config.slippage_open_bps, "slippage_std_bps": config.slippage_std_bps, "target_penetration_ticks": config.target_penetration_ticks, "borrow_rate_annual": config.borrow_rate_annual, "max_holding_days": config.max_holding_days, "earnings_blackout_days": config.earnings_blackout_days, "max_leverage": config.max_leverage, "min_commission": config.min_commission}
    if trades.empty:
        return {"total_return_dollars": 0.0, "total_return_pct": 0.0, "ending_capital": config.initial_capital, "cagr_pct": np.nan, "annualized_sharpe": np.nan, "win_rate_pct": np.nan, "profit_factor": np.nan, "max_drawdown_pct": 0.0, "average_holding_bars": np.nan, "days_skipped_pct": 100.0, **{f"rejected_{key}": value for key, value in rejected.items()}, **assumptions}
    final = config.initial_capital + trades["pnl"].sum()
    elapsed_days = max((trades["exit_time"].max() - trades["entry_time"].min()).days, 1)
    years = elapsed_days / 365.25
    cagr = (final / config.initial_capital) ** (1 / years) - 1 if years >= 1 / 365.25 else np.nan
    gains, losses = trades.loc[trades.pnl > 0, "pnl"].sum(), -trades.loc[trades.pnl < 0, "pnl"].sum()
    curve = pd.concat([pd.Series([config.initial_capital]), equity_curve.dropna()], ignore_index=True)
    drawdown = curve / curve.cummax() - 1
    daily_equity = equity_curve.resample("1D").last().dropna()
    returns = daily_equity.pct_change().dropna()
    sharpe = np.sqrt(252) * returns.mean() / returns.std(ddof=1) if len(returns) > 1 and returns.std(ddof=1) > 0 else np.nan
    skipped_pct = 100 * rejected["no_opening_setup"] / len(daily)
    return {"total_return_dollars": final - config.initial_capital, "total_return_pct": 100 * (final / config.initial_capital - 1), "ending_capital": final, "cagr_pct": 100 * cagr if pd.notna(cagr) else np.nan, "annualized_sharpe": sharpe, "win_rate_pct": 100 * (trades.pnl > 0).mean(), "profit_factor": gains / losses if losses else np.inf, "max_drawdown_pct": 100 * drawdown.min(), "average_holding_bars": trades.holding_bars.mean(), "days_skipped_pct": skipped_pct, **{f"rejected_{key}": value for key, value in rejected.items()}, **assumptions}


def plot_strategy(result: dict, start=None, end=None):
    """Return a matplotlib figure for visual inspection of bars, levels, and trades."""
    import matplotlib.pyplot as plt
    bars, trades = result["bars"].loc[start:end], result["trades"]
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.plot(bars.index, bars["Close"], color="black", lw=0.8, label="M15 close")
    for column, label, color in [("pdh", "PDH", "tab:red"), ("pdl", "PDL", "tab:blue"), ("sweep_pdh", "Sweep PDH", "darkred"), ("sweep_pdl", "Sweep PDL", "navy")]:
        if column in bars: ax.plot(bars.index, bars[column], lw=0.8, alpha=0.7, color=color, label=label)
    for low, high, color, label in [("pdh_ci_low", "pdh_ci_high", "salmon", "PDH CI"), ("pdl_ci_low", "pdl_ci_high", "lightblue", "PDL CI")]:
        ax.fill_between(bars.index, bars[low], bars[high], color=color, alpha=0.18, label=label)
    subset = trades[trades.entry_time.between(bars.index.min(), bars.index.max())]
    for _, trade in subset.iterrows():
        ax.scatter(trade.entry_time, trade.entry_price, marker="^" if trade.side == "LONG" else "v", color="green" if trade.side == "LONG" else "red", zorder=5)
        if pd.notna(trade.exit_time): ax.scatter(trade.exit_time, trade.exit_price, marker="x", color="black", zorder=5)
    ax.set(title="PDH / PDL sweep strategy", ylabel="Price")
    ax.legend(ncol=3, fontsize=8); ax.grid(alpha=0.2); fig.autofmt_xdate()
    return fig
