"""Run this file directly to download data, backtest, and save a chart."""

# %%
# Jupyter-friendly cells (VS Code recognizes # %% delimiters).
import pandas as pd

from strategy import StrategyConfig, download_yahoo_15m, download_yahoo_events, load_bars, plot_strategy, run_backtest

def main():
    """Run the SPY example and return its backtest results."""
    bars = download_yahoo_15m("SPY", period="60d")
    earnings_dates, dividends = download_yahoo_events("SPY")
    # For longer testing, replace the preceding line with:
    # bars = load_bars("data/SPY_15m.parquet")
    result = run_backtest(bars, StrategyConfig(
        initial_capital=100_000.0,
        min_commission=9.0,
        ci_window=20,
        ci_method="mean_se",
    ), earnings_dates=earnings_dates, dividends=dividends)

    print("\nPerformance summary")
    print(pd.Series(result["metrics"], name="value").round(4).to_string())
    print("\nMost recent closed trades")
    print(result["trades"].tail(10).to_string(index=False))
    if result["open_position"]:
        print("\nOpen position at end of data:", result["open_position"])

    chart = plot_strategy(result)
    chart.savefig("backtest_chart.png", dpi=160, bbox_inches="tight")
    print("\nSaved chart: backtest_chart.png")
    import matplotlib.pyplot as plt
    plt.show()
    return result


if __name__ == "__main__":
    main()
