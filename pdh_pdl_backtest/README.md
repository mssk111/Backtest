# PDH / PDL Sweep + 95% CI backtest

`strategy.py` is a notebook-friendly, no-look-ahead M15 backtest for the supplied rules.

```bash
cd pdh_pdl_backtest
python -m pip install -r requirements.txt
jupyter notebook
```

In a notebook, run:

```python
from strategy import StrategyConfig, download_yahoo_15m, load_bars, run_backtest, plot_strategy

bars = download_yahoo_15m("SPY", period="60d")
# Or: bars = load_bars("data/SPY_15m.parquet")
result = run_backtest(bars, StrategyConfig(ci_window=20, ci_method="mean_se"))
result["trades"], result["metrics"]
plot_strategy(result)
```

## Run directly

Open `run_backtest.py` in VS Code and click **Run Python File** (the triangle
in the upper-right). It prints the metrics and latest trades, opens the chart,
and saves `backtest_chart.png` in this folder. Edit `"SPY"` in
`example_notebook.py` to use another ticker.

## Run every current S&P 500 ticker

Open `run_sp500_backtest.py` in VS Code and click **Run Python File**. It gets
the current constituent table, translates Yahoo's dot-share-class symbols (for
example `BRK.B` to `BRK-B`), then runs one independent backtest per ticker.
The batch can take several minutes and Yahoo can occasionally reject a symbol
or rate-limit a download; such failures are recorded and the batch continues.

It creates `sp500_results/<timestamp>/` containing `constituents.csv`, ranked
`metrics.csv`, combined `trades.csv`, `before_vs_after_summary.csv`, and
`errors.csv`. `trades.csv` contains only the live-rule trades; the optional
friction-free comparison trades are in `baseline_trades.csv`. Each result is an
independent $100,000 strategy test, not a single portfolio or a trade list.
Because the list is current constituents, it has survivorship bias and should
not be used to infer historical index performance.

## Live-like execution assumptions

The engine logs its settings in every result row. It uses 15 bps adverse entry
slippage at 09:45 ET, 10 bps for market/time exits (15 bps at 10:00 ET), and
requires a $0.01 target penetration before a limit target fills. Short trades
include a 1.5% annualized daily borrow charge and Yahoo dividends when
available. Entries are blocked in the two trading sessions before recorded
earnings dates, low-volume shorts are rejected, positions use a 50% Reg-T
initial-margin check with a 2.0x leverage cap, and remaining trades are force
closed after five trading days or at the end of the data. `trades.csv` contains
the signal/order timestamps, costs, borrow/dividend debits, margin fields, and
`exit_reason`; `metrics.csv` includes rejection counts and all assumptions.

Yahoo's intraday API generally only exposes around 60 calendar days of 15-minute data. Use `load_bars` with CSV/Parquet for a longer evaluation.

## Execution assumptions

- Only the first regular-session 15-minute bar (normally 09:30–09:45 ET) can create a setup. It must touch the appropriate level/zone; otherwise that trading day is skipped. The immediately following 15-minute candle confirms direction; entry is at that candle's **close**.
- A day’s CI columns are shifted one session. They contain data from earlier completed days only. Sweep CI samples omit days with no sweep.
- Longs exit when `High >= pdl_ci_high`; shorts cover when `Low <= pdh_ci_low`. If a bar opens through the target, it uses the opening price; otherwise it uses the target price.
- Only one position may be open. An open position blocks setups and can carry overnight. Commission and slippage are applied on both sides of a closed trade.
- Bars are filtered to the regular US session, 09:30–16:00 America/New_York by default. Change the config for a different instrument/session.
- The default backtest capital is $100,000. Commission is percentage-based with a $9 minimum on entry and a $9 minimum on exit.

This is a research backtest, not a prediction or trading recommendation. Validate results with enough local history and realistic fill assumptions before relying on them.
