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


@dataclass
class StrategyConfig:
    ci_window: int = 20
    ci_method: Literal["mean_se", "percentile"] = "mean_se"
    allow_overnight_hold: bool = True
    commission_pct: float = 0.0005
    slippage_pct: float = 0.0002
    initial_capital: float = 100_000.0
    regular_session_only: bool = True
    session_start: str = "09:30"
    session_end: str = "16:00"
    bearish_includes_doji: bool = True
    pdh_touch_uses_ci: bool = False
    min_commission: float = 9.0

    def __post_init__(self) -> None:
        if self.ci_method not in CI_METHODS:
            raise ValueError(f"ci_method must be one of {sorted(CI_METHODS)}")
        if self.ci_window < 2:
            raise ValueError("ci_window must be at least 2")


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
    daily_ohlc = work.groupby("trade_date").agg(day_high=("High", "max"), day_low=("Low", "min"))
    daily = daily_ohlc.copy()
    daily["pdh"] = daily["day_high"].shift(1)
    daily["pdl"] = daily["day_low"].shift(1)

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
    merge_cols = [c for c in daily.columns if c not in {"day_high", "day_low"}]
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


def run_backtest(bars: pd.DataFrame, config: StrategyConfig = StrategyConfig()) -> dict[str, pd.DataFrame | dict]:
    """Run the strategy and return annotated bars, daily diagnostics, trades and metrics."""
    bars, daily = prepare_levels(bars, config)
    records: list[dict] = []
    equity_rows: list[dict] = []
    position: dict | None = None
    capital = config.initial_capital
    skipped_days: set = set()

    # A pending setup records a touch; its immediate following completed bar decides.
    pending: dict | None = None
    for timestamp, bar in bars.iterrows():
        day = timestamp.date()

        # First, exits can occur on any later bar, even across sessions.
        if position is not None and timestamp > position["entry_time"]:
            target = position["cover_target"]
            if position["side"] == "LONG" and bar["High"] >= target:
                raw_exit = max(float(bar["Open"]), target)
                capital = _close_position(position, timestamp, raw_exit, config, records)
                position = None
                equity_rows.append({"time": timestamp, "equity": capital})
                continue
            elif position["side"] == "SHORT" and bar["Low"] <= target:
                raw_exit = min(float(bar["Open"]), target)
                capital = _close_position(position, timestamp, raw_exit, config, records)
                position = None
                equity_rows.append({"time": timestamp, "equity": capital})
                continue

        if position is not None:
            equity_rows.append(_equity_row(timestamp, position, float(bar["Close"]), capital))
            continue
        if pending is not None:
            # Confirmation must be the next bar and in the same trading day.
            if pending["confirm_time"] == timestamp:
                bullish = bar["Close"] > bar["Open"]
                bearish = bar["Close"] <= bar["Open"] if config.bearish_includes_doji else bar["Close"] < bar["Open"]
                side = "LONG" if pending["kind"] == "PDL" and bullish else "SHORT" if pending["kind"] == "PDH" and bearish else None
                if side:
                    target = float(bar["pdl_ci_high"] if side == "LONG" else bar["pdh_ci_low"])
                    if np.isfinite(target):
                        position = _open_position(timestamp, side, pending["scenario"], float(bar["Close"]), target, capital, config)
                    else:
                        skipped_days.add(day)
                else:
                    skipped_days.add(day)
                pending = None
            else:
                pending = None

        # Only the first completed M15 candle after the regular-session open can
        # initiate a setup. Any later touch is deliberately ignored for the day.
        if bar["bar_in_session"] != 1:
            equity_rows.append(_equity_row(timestamp, position, float(bar["Close"]), capital) if position else {"time": timestamp, "equity": capital})
            continue

        # At least a CI and previous-day levels are needed before looking for a setup.
        pdl_touch = pd.notna(bar["pdl_ci_low"]) and bar["Low"] <= bar["pdl_ci_high"] and bar["High"] >= bar["pdl_ci_low"]
        if config.pdh_touch_uses_ci:
            pdh_touch = pd.notna(bar["pdh_ci_low"]) and bar["Low"] <= bar["pdh_ci_high"] and bar["High"] >= bar["pdh_ci_low"]
        else:
            pdh_touch = pd.notna(bar["pdh"]) and bar["High"] >= bar["pdh"]
        if (pdl_touch or pdh_touch) and pending is None:
            # PDL takes priority when one unusually wide candle touches both zones.
            kind = "PDL" if pdl_touch else "PDH"
            pending = {"kind": kind, "scenario": f"{kind}_touch_next_bar_confirmation", "confirm_time": timestamp + pd.Timedelta(minutes=15)}
        else:
            skipped_days.add(day)

        equity_rows.append(_equity_row(timestamp, position, float(bar["Close"]), capital) if position else {"time": timestamp, "equity": capital})

    trades = pd.DataFrame(records, columns=["entry_time", "exit_time", "side", "scenario", "entry_price", "cover_target", "exit_price", "holding_bars", "pnl", "return_pct"])
    equity = pd.DataFrame(equity_rows).drop_duplicates("time", keep="last").set_index("time")
    closed_equity = config.initial_capital + trades["pnl"].cumsum() if not trades.empty else pd.Series(dtype=float)
    metrics = performance_summary(trades, daily, skipped_days, config, closed_equity)
    return {"bars": bars, "daily": daily, "trades": trades, "equity": equity, "metrics": metrics, "open_position": position}


def _open_position(time, side, scenario, raw_price, target, capital, config):
    price = raw_price * (1 + config.slippage_pct if side == "LONG" else 1 - config.slippage_pct)
    return {"entry_time": time, "side": side, "scenario": scenario, "entry_price": price, "cover_target": target, "entry_bar": time, "quantity": capital / price, "allocated_capital": capital}


def _close_position(pos, time, raw_price, config, records):
    side = pos["side"]
    exit_price = raw_price * (1 - config.slippage_pct if side == "LONG" else 1 + config.slippage_pct)
    q = pos["quantity"]
    gross = (exit_price - pos["entry_price"]) * q if side == "LONG" else (pos["entry_price"] - exit_price) * q
    # Commission is charged on entry and exit separately, with a $9 minimum
    # for each side. The percentage rate applies only when it is greater.
    entry_fee = max(q * pos["entry_price"] * config.commission_pct, config.min_commission)
    exit_fee = max(q * exit_price * config.commission_pct, config.min_commission)
    fees = entry_fee + exit_fee
    pnl = gross - fees
    records.append({**{k: pos[k] for k in ["entry_time", "side", "scenario", "entry_price", "cover_target"]}, "exit_time": time, "exit_price": exit_price, "holding_bars": int((time - pos["entry_time"]) / pd.Timedelta(minutes=15)), "pnl": pnl, "return_pct": pnl / pos["allocated_capital"]})
    return pos["allocated_capital"] + pnl


def _equity_row(time, pos, mark, capital):
    # Mark-to-market uses entry notional; it is diagnostic only while a trade is open.
    if pos is None:
        return {"time": time, "equity": np.nan}
    gross = (mark - pos["entry_price"]) * pos["quantity"] if pos["side"] == "LONG" else (pos["entry_price"] - mark) * pos["quantity"]
    return {"time": time, "equity": capital + gross}


def performance_summary(trades, daily, skipped_days, config, closed_equity) -> dict:
    if trades.empty:
        return {"total_return_dollars": 0.0, "total_return_pct": 0.0, "ending_capital": config.initial_capital, "cagr_pct": np.nan, "win_rate_pct": np.nan, "profit_factor": np.nan, "max_drawdown_pct": 0.0, "average_holding_bars": np.nan, "days_skipped_pct": 100.0}
    final = config.initial_capital + trades["pnl"].sum()
    elapsed_days = max((trades["exit_time"].max() - trades["entry_time"].min()).days, 1)
    years = elapsed_days / 365.25
    cagr = (final / config.initial_capital) ** (1 / years) - 1 if years >= 1 / 365.25 else np.nan
    gains, losses = trades.loc[trades.pnl > 0, "pnl"].sum(), -trades.loc[trades.pnl < 0, "pnl"].sum()
    curve = pd.concat([pd.Series([config.initial_capital]), closed_equity], ignore_index=True)
    drawdown = curve / curve.cummax() - 1
    # A day is skipped only when no closed trade was active at any point that day.
    active_days = set()
    for trade in trades.itertuples(index=False):
        active_days.update(pd.date_range(trade.entry_time.date(), trade.exit_time.date(), freq="D").date)
    skipped_pct = 100 * sum(day not in active_days for day in daily.index) / len(daily)
    return {"total_return_dollars": final - config.initial_capital, "total_return_pct": 100 * (final / config.initial_capital - 1), "ending_capital": final, "cagr_pct": 100 * cagr if pd.notna(cagr) else np.nan, "win_rate_pct": 100 * (trades.pnl > 0).mean(), "profit_factor": gains / losses if losses else np.inf, "max_drawdown_pct": 100 * drawdown.min(), "average_holding_bars": trades.holding_bars.mean(), "days_skipped_pct": skipped_pct}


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
