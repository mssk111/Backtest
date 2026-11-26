"""Run the PDH/PDL backtest independently for every current S&P 500 ticker.

Open this file in VS Code and use the Run Python File button. Results are
written to a timestamped `sp500_results` subfolder beside this script.
"""
from __future__ import annotations

from datetime import datetime
from io import StringIO
from pathlib import Path
import time
from urllib.request import Request, urlopen

from run_backtest import install_requirements_if_needed

CONSTITUENTS_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
PERIOD = "60d"  # Yahoo's usual maximum lookback for 15-minute bars.
PAUSE_SECONDS = 0.2  # Gentle pacing helps reduce Yahoo rate-limit errors.


def current_sp500() -> pd.DataFrame:
    """Get current members and translate dot-share-class symbols for Yahoo."""
    import pandas as pd

    request = Request(
        CONSTITUENTS_URL,
        headers={
            "User-Agent": "Backtest/1.0 (S&P 500 constituent data)",
            "Accept": "text/html",
        },
    )
    try:
        with urlopen(request, timeout=30) as response:
            html = response.read().decode("utf-8")
    except Exception as exc:
        raise RuntimeError(f"Could not download S&P 500 constituents: {exc}") from exc

    tables = pd.read_html(StringIO(html))
    members = next(table for table in tables if "Symbol" in table.columns)
    columns = [column for column in ["Symbol", "Security", "GICS Sector"] if column in members.columns]
    members = members[columns].copy()
    members = members.rename(columns={"Symbol": "symbol", "Security": "security", "GICS Sector": "sector"})
    members["yahoo_symbol"] = members["symbol"].str.replace(".", "-", regex=False)
    return members


def save_frames(output_dir: Path, metrics: list[dict], trades: list[pd.DataFrame], errors: list[dict]) -> None:
    """Save progress after every ticker so an interrupted batch retains results."""
    import pandas as pd

    metrics_frame = pd.DataFrame(metrics)
    if not metrics_frame.empty:
        metrics_frame = metrics_frame.sort_values("total_return_pct", ascending=False)
    metrics_frame.to_csv(output_dir / "metrics.csv", index=False)
    trade_log = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    trade_log.to_csv(output_dir / "trades.csv", index=False)
    pd.DataFrame(errors).to_csv(output_dir / "errors.csv", index=False)


def main() -> Path:
    install_requirements_if_needed()
    from strategy import StrategyConfig, download_yahoo_15m, run_backtest

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(__file__).with_name("sp500_results") / stamp
    output_dir.mkdir(parents=True, exist_ok=False)

    members = current_sp500()
    members.to_csv(output_dir / "constituents.csv", index=False)
    print(f"Loaded {len(members)} current constituent symbols. Results: {output_dir}")
    print("Each ticker is a separate $100,000 backtest; this is not a combined portfolio.")

    config = StrategyConfig(initial_capital=100_000.0, min_commission=9.0, ci_window=20, ci_method="mean_se")
    metrics: list[dict] = []
    trades: list[pd.DataFrame] = []
    errors: list[dict] = []

    for number, member in enumerate(members.itertuples(index=False), start=1):
        print(f"[{number}/{len(members)}] {member.yahoo_symbol}")
        try:
            bars = download_yahoo_15m(member.yahoo_symbol, period=PERIOD)
            result = run_backtest(bars, config)
            row = {
                "symbol": member.symbol,
                "yahoo_symbol": member.yahoo_symbol,
                "security": getattr(member, "security", ""),
                "sector": getattr(member, "sector", ""),
                "closed_trades": len(result["trades"]),
                **result["metrics"],
            }
            metrics.append(row)
            if not result["trades"].empty:
                ticker_trades = result["trades"].copy()
                ticker_trades.insert(0, "symbol", member.symbol)
                trades.append(ticker_trades)
        except Exception as exc:  # Continue if Yahoo lacks a symbol or rate-limits it.
            errors.append({"symbol": member.symbol, "yahoo_symbol": member.yahoo_symbol, "error": str(exc)})
            print(f"  Skipped: {exc}")
        finally:
            save_frames(output_dir, metrics, trades, errors)
            time.sleep(PAUSE_SECONDS)

    print("\nFinished.")
    print(f"Successful: {len(metrics)} | Skipped/errors: {len(errors)}")
    print(f"Ranked results: {output_dir / 'metrics.csv'}")
    print(f"Combined trade log: {output_dir / 'trades.csv'}")
    return output_dir


if __name__ == "__main__":
    main()
