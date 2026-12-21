# SKU Demand Forecasting for Store Replenishment

Daily item-store demand forecasts on the M5 (Walmart) dataset, turned into a reorder policy that shows the stockout vs excess-stock trade-off at different service levels.

> Headline results will appear here once Milestone 5 is complete. Every number will come from code that ran.

## Status

| Milestone | State |
| --- | --- |
| 1. Data ready | Done: 46.8M item-days, 5.0% flagged as probable stockouts |
| 2. EDA | Done: 69% of series intermittent, FOODS +18% on SNAP days |
| 3. Point model beats baselines | Done: WRMSSE 0.602, 32.7% below seasonal naive, better than both baselines in all 3 folds |
| 4. Quantiles calibrated | Done: P80, P90 and P95 within 1 point of target; P50 misses (64.9%, whole-unit sales); pinball below both baselines at every level |
| 5. Simulation and write-up | Not started |

## How to run

1. Download the data from [Kaggle M5](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data). Accept the rules first. Unzip `sales_train_evaluation.csv`, `calendar.csv` and `sell_prices.csv` into `data/raw/`.
2. Install: `python -m venv .venv`, activate it, then `pip install -e .[dev]`.
3. Run: `make data` (or `python -m forecast data`). Add `--sample` (`make data ARGS=--sample`) to run on one store and one category.

Then `make eda` (or `python -m forecast eda`) builds the EDA tables that `notebooks/01_eda.ipynb` reads.

Then `make train` (or `python -m forecast train`) runs the 3-fold backtest. The full run takes about 3 hours on a 16 GB laptop. If it is interrupted, run it again and it resumes from the last finished store.

Then `make quantiles` (or `python -m forecast quantiles`) trains the P50 to P95 models and scores calibration. It takes about 5 hours and also resumes if interrupted.

Tests: `pytest`.

All settings live in `configs/config.yaml`.
