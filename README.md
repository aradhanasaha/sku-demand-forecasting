# SKU Demand Forecasting for Store Replenishment

Daily item-store demand forecasts on the M5 (Walmart) dataset, turned into a reorder policy that shows the stockout vs excess-stock trade-off at different service levels.

**Results** (3 rolling backtest windows, 30,490 item-stores, every number from code that ran):
- **Ordering at the P90 forecast fills 95.3% of demand with 4.1 days of cover.** That is 13.3% less stock than the 28-day-average baseline needs for the same fill rate.
- **Forecast accuracy:** WRMSSE 0.602 vs 0.894 for seasonal naive (32.7% lower), better than both baselines in all 3 folds.
- **Quantiles:** P80, P90 and P95 within 1 point of target. P50 misses (64.9%) because 56% of item-days sell nothing.
- **Recommendation:** order at P90 in all categories; P95 costs about 3 times more stock per extra fill-rate point.

## Status

| Milestone | State |
| --- | --- |
| 1. Data ready | Done: 46.8M item-days, 5.0% flagged as probable stockouts |
| 2. EDA | Done: 69% of series intermittent, FOODS +18% on SNAP days |
| 3. Point model beats baselines | Done: WRMSSE 0.602, 32.7% below seasonal naive, better than both baselines in all 3 folds |
| 4. Quantiles calibrated | Done: P80, P90 and P95 within 1 point of target; P50 misses (64.9%, whole-unit sales); pinball below both baselines at every level |
| 5. Simulation and write-up | Done: P90 ordering fills 95.3% of demand with 4.1 days of cover, 13.3% less stock than the baseline |

## How to run

1. Download the data from [Kaggle M5](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data). Accept the rules first. Unzip `sales_train_evaluation.csv`, `calendar.csv` and `sell_prices.csv` into `data/raw/`.
2. Install: `python -m venv .venv`, activate it, then `pip install -e .[dev]`.
3. Run: `make data` (or `python -m forecast data`). Add `--sample` (`make data ARGS=--sample`) to run on one store and one category.

Then `make eda` (or `python -m forecast eda`) builds the EDA tables that `notebooks/01_eda.ipynb` reads.

Then `make train` (or `python -m forecast train`) runs the 3-fold backtest. The full run takes about 3 hours on a 16 GB laptop. If it is interrupted, run it again and it resumes from the last finished store.

Then `make quantiles` (or `python -m forecast quantiles`) trains the P50 to P95 models and scores calibration. It takes about 5 hours and also resumes if interrupted.

Finally `make simulate` (or `python -m forecast simulate`) runs the replenishment simulation in under a minute. `notebooks/02_results.ipynb` draws the result charts. Full write-up: [reports/results.md](reports/results.md).

Tests: `pytest`.

All settings live in `configs/config.yaml`.
