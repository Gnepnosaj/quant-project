# Quant Project

## README Summary
Momentum (12-1) — Long-Only, US Large Caps, 2018–2024
Universe: ~55 large-cap tickers; Rebalance: Monthly; Top-N: 20 (equal weight)
Signal: 12-month cumulative return minus last month (12-1 momentum)
Costs: 20 bps one-way; Data: Yahoo Finance (adj close)
Results (after costs): CAGR ≈ 20.5%, Sharpe ≈ 1.28, MaxDD ≈ −20%
Notes: Includes turnover-aware costs, out-of-sample check (2022–2024), parameter sweep (lookback / Top-N / costs).
Artifacts: equity.png, drawdown.png, annual_heatmap.png, summary.csv
Assumptions & Limitations
Survivorship bias may exist (current constituents used as a demo). No intraday slippage model. Educational research prototype.

## How to Run
```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.fetch_prices --tickers AAPL MSFT GOOGL --start 2018-01-01 --end 2025-01-01
python -m src.plot_prices --data data/prices.parquet --output data/prices_plot.png
python -m src.run_backtest --top 20 --costs_bps 10 --long_only 1 --start 2014-01-01 --end 2025-01-01
```

## Project Structure
```
quant-project/
|-- data/                # stores parquet/plot/backtest outputs
|-- report/              # charts and CSV files from run_backtest
|-- src/
|   |-- fetch_prices.py   # download and clean raw prices
|   |-- plot_prices.py    # draw normalized price curves
|   |-- indicators.py     # technical signals (12-1 momentum)
|   |-- portfolio.py      # Top-N selection and weighting
|   |-- backtest.py       # vectorized backtest engine
|   |-- metrics.py        # performance metrics
|   |-- report.py         # report writer
|-- requirements.txt
|-- README.md
```

## Virtual Environment
1. `python -m venv .venv`
2. `. .\.venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt` (pandas, numpy, yfinance, matplotlib, etc.)
4. Confirm `pip list` shows these core packages before running any scripts.

## Fetch Price Data (`src/fetch_prices.py`)
- Defaults: `AAPL MSFT GOOGL`, `2018-01-01` through `2025-01-01`.
- Output file: `data/prices.parquet`.
- Example:
  ```powershell
  python -m src.fetch_prices --tickers AAPL MSFT GOOGL --start 2018-01-01 --end 2025-01-01
  ```
- The script prints the row/column counts and covered date range (for example, `Saved 1761 rows x 3 cols spanning ...`).
- If `pyarrow` or `fastparquet` is missing, the script falls back to pickle serialization while keeping the same path; install `pyarrow` and rerun to produce a true Parquet file.

## Plot Normalized Prices (`src/plot_prices.py`)
- Reads `data/prices.parquet`, takes the first three tickers by default, and normalizes each series to 1.0 on the first date.
- Output image: `data/prices_plot.png`.
- Example:
  ```powershell
  python -m src.plot_prices --data data/prices.parquet --output data/prices_plot.png
  ```
- Optional flags `--tickers`, `--start`, and `--end` control which symbols and date window are shown.

## Backtest (Top-N Momentum)
- Run after activating the virtual environment:
  ```powershell
  python -m src.run_backtest --top 20 --costs_bps 10 --long_only 1 --start 2014-01-01 --end 2025-01-01
  ```
- Produces `report/equity.png`, `report/drawdown.png`, `report/turnover.png`, `report/annual_heatmap.png`, and `report/summary.csv`.
- The console logs the sample window, number of tradable symbols, and Sharpe/MaxDD/CAGR metrics; if the lookback window covers fewer than two years it prints an additional “momentum window too short” warning.

### Reproduce README Results
Use the exact parameters below to regenerate the figures shown later in this document. The command writes all charts and CSV files to `report/lo_resume`.
```powershell
python -m src.run_backtest --lookback_months 12 --top 20 --costs_bps 20 --long_only 1 --loss_limit_bps 100000 --start 2018-01-01 --end 2025-01-01 --report_dir report/lo_resume
```

## Sample Results
The current README highlights the net asset value path and drawdown profile from the command above.

![Net Asset Value Curve](report/lo_resume/equity.png)

![Drawdown Curve](report/lo_resume/drawdown.png)

## Troubleshooting
- **Network or certificate errors**: the script reports `Price download failed`; verify proxy settings, certificates, or retry later.
- **Empty data frames**: invalid tickers or date ranges raise explicit errors; double-check the symbols or shorten the window.
- **Missing Parquet engine**: the workflow auto-downgrades to pickle storage and keeps the same path; install `pyarrow` before rerunning `fetch_prices.py` for real Parquet output.
- **Missing input files**: `plot_prices.py` and `run_backtest.py` warn when inputs are absent or columns are insufficient; run `fetch_prices.py` first.
