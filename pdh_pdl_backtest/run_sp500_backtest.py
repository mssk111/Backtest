"""Run the PDH/PDL backtest independently for every current S&P 500 ticker.

Open this file in VS Code and use the Run Python File button. Results are
written to a timestamped `sp500_results` subfolder beside this script.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time

from run_backtest import install_requirements_if_needed

CONSTITUENTS_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
PERIOD = "60d"  # Yahoo's usual maximum lookback for 15-minute bars.
PAUSE_SECONDS = 0.2  # Gentle pacing helps reduce Yahoo rate-limit errors.


def current_sp500() -> pd.DataFrame:
    """Get current members and translate dot-share-class symbols for Yahoo."""
    import pandas as pd

    tables = pd.read_html(CONSTITUENTS_URL)
    members = next(table for table in tables if "Symbol" in table.columns)
    columns = [column for column in ["Symbol", "Security", "GICS Sector"] if column in members.columns]
    members = members[columns].copy()
    members = members.rename(columns={"Symbol": "symbol", "Security": "security", "GICS Sector": "sector"})
    members["yahoo_symbol"] = members["symbol"].str.replace(".", "-", regex=False)
    return members


def save_frames(output_dir: Path, metrics: list[dict], trades: list[pd.DataFrame], baseline_trades: list[pd.DataFrame], errors: list[dict]) -> None:
    """Save progress after every ticker so an interrupted batch retains results."""
    import pandas as pd

    metrics_frame = pd.DataFrame(metrics)
    if not metrics_frame.empty:
        metrics_frame = metrics_frame.sort_values("total_return_pct", ascending=False)
    metrics_frame.to_csv(output_dir / "metrics.csv", index=False)
    trade_log = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    trade_log.to_csv(output_dir / "trades.csv", index=False)
    baseline_log = pd.concat(baseline_trades, ignore_index=True) if baseline_trades else pd.DataFrame()
    baseline_log.to_csv(output_dir / "baseline_trades.csv", index=False)
    pd.DataFrame(errors).to_csv(output_dir / "errors.csv", index=False)


def comparison_summary(metrics: list[dict], trades: list[pd.DataFrame]) -> pd.DataFrame:
    """Cross-sectional before/after comparison; not a shared-capital portfolio."""
    import pandas as pd

    all_trades = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    rows = []
    for label, prefix in [("before_baseline", "before_"), ("after_live", "")]:
        subset = all_trades[all_trades["assumption_set"] == label] if not all_trades.empty else pd.DataFrame()
        positive = subset.loc[subset["pnl"] > 0, "pnl"].sum() if not subset.empty else 0.0
        negative = -subset.loc[subset["pnl"] < 0, "pnl"].sum() if not subset.empty else 0.0
        metric_frame = pd.DataFrame(metrics)
        drawdown_column, sharpe_column = f"{prefix}max_drawdown_pct", f"{prefix}annualized_sharpe"
        rows.append({
            "assumption_set": label,
            "total_pnl_dollars": subset["pnl"].sum() if not subset.empty else 0.0,
            "win_rate_pct": 100 * (subset["pnl"] > 0).mean() if not subset.empty else float("nan"),
            "profit_factor": positive / negative if negative else float("inf"),
            # These are cross-sectional statistics of independent tickers.
            "worst_single_name_max_drawdown_pct": metric_frame[drawdown_column].min() if drawdown_column in metric_frame else float("nan"),
            "median_annualized_sharpe": metric_frame[sharpe_column].median() if sharpe_column in metric_frame else float("nan"),
            "closed_trades": len(subset),
        })
    return pd.DataFrame(rows)


def main() -> Path:
    install_requirements_if_needed()
    from strategy import StrategyConfig, download_yahoo_15m, download_yahoo_events, run_backtest

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(__file__).with_name("sp500_results") / stamp
    output_dir.mkdir(parents=True, exist_ok=False)

    members = current_sp500()
    members.to_csv(output_dir / "constituents.csv", index=False)
    print(f"Loaded {len(members)} current constituent symbols. Results: {output_dir}")
    print("Each ticker is a separate $100,000 backtest; it applies per-position Reg-T limits, not a shared multi-name portfolio.")

    config = StrategyConfig(initial_capital=100_000.0, min_commission=9.0, ci_window=20, ci_method="mean_se")
    # Comparator: same signal timing, but without the new execution/risk/event
    # assumptions. It is an attribution baseline, not a claim about old fills.
    baseline_config = StrategyConfig(initial_capital=100_000.0, min_commission=9.0, ci_window=20, ci_method="mean_se", slippage_open_bps=0, slippage_std_bps=0, target_penetration_ticks=0, borrow_rate_annual=0, max_holding_days=10_000, earnings_blackout_days=0, min_short_daily_volume=0)
    metrics: list[dict] = []
    trades: list[pd.DataFrame] = []
    baseline_trades: list[pd.DataFrame] = []
    errors: list[dict] = []

    for number, member in enumerate(members.itertuples(index=False), start=1):
        print(f"[{number}/{len(members)}] {member.yahoo_symbol}")
        try:
            bars = download_yahoo_15m(member.yahoo_symbol, period=PERIOD)
            earnings_dates, dividends = download_yahoo_events(member.yahoo_symbol)
            before = run_backtest(bars, baseline_config)
            result = run_backtest(bars, config, earnings_dates=earnings_dates, dividends=dividends)
            row = {
                "symbol": member.symbol,
                "yahoo_symbol": member.yahoo_symbol,
                "security": getattr(member, "security", ""),
                "sector": getattr(member, "sector", ""),
                "closed_trades": len(result["trades"]),
                **{f"before_{key}": value for key, value in before["metrics"].items()},
                **result["metrics"],
            }
            metrics.append(row)
            for label, backtest, destination in [("before_baseline", before, baseline_trades), ("after_live", result, trades)]:
                if not backtest["trades"].empty:
                    ticker_trades = backtest["trades"].copy()
                    ticker_trades.insert(0, "assumption_set", label)
                    ticker_trades.insert(0, "symbol", member.symbol)
                    destination.append(ticker_trades)
        except Exception as exc:  # Continue if Yahoo lacks a symbol or rate-limits it.
            errors.append({"symbol": member.symbol, "yahoo_symbol": member.yahoo_symbol, "error": str(exc)})
            print(f"  Skipped: {exc}")
        finally:
            save_frames(output_dir, metrics, trades, baseline_trades, errors)
            time.sleep(PAUSE_SECONDS)

    comparison = comparison_summary(metrics, [*baseline_trades, *trades])
    comparison.to_csv(output_dir / "before_vs_after_summary.csv", index=False)
    print("\nBefore vs. after (cross-sectional, independent ticker tests)")
    print(comparison.round(4).to_string(index=False))
    print("\nFinished.")
    print(f"Successful: {len(metrics)} | Skipped/errors: {len(errors)}")
    print(f"Ranked results: {output_dir / 'metrics.csv'}")
    print(f"Combined trade log: {output_dir / 'trades.csv'}")
    print(f"Baseline-only trade log: {output_dir / 'baseline_trades.csv'}")
    print(f"Comparison: {output_dir / 'before_vs_after_summary.csv'}")
    return output_dir


if __name__ == "__main__":
    main()
