# SKU Demand Forecasting for Store Replenishment

Daily item-store demand forecasts on the M5 (Walmart) dataset, turned into a reorder policy that shows the stockout vs excess-stock trade-off at different service levels.

**Results** (3 rolling backtest windows, 30,490 item-stores, every number from code that ran):
- **Ordering at the P90 forecast fills 95.3% of demand with 4.1 days of cover.** That is 13.3% less stock than the 28-day-average baseline needs for the same fill rate.
- **Forecast accuracy:** WRMSSE 0.602 vs 0.894 for seasonal naive (32.7% lower), better than both baselines in all 3 folds.
- **Quantiles:** P80, P90 and P95 within 1 point of target. P50 misses (64.9%) because 56% of item-days sell nothing.
- **Recommendation:** order at P90 in all categories; P95 costs about 3 times more stock per extra fill-rate point.

![Fill rate vs stock held, by category](reports/figures/results_3_fill_rate_vs_stock.png)

*Each point is an ordering level (P80, P90, P95). Up is fewer lost sales, right is more stock held. The blue line reaches the same fill rate with less stock.*

## Approach

1. **Data.** 30,490 item-store series over 1,941 days, melted to 46.8M item-days. Days before an item's first sale are dropped. Probable stockouts are flagged: 7 or more zero days in a row for an item that had been selling at least 1 unit a day. That is 5.0% of item-days, 7.9% in FOODS.
2. **Point forecast.** One LightGBM model per store with a Tweedie loss, which suits many zeros and a long tail. Features: sales lags and rolling averages at least 28 days old, price and promotions, weekday, events and SNAP days. Flagged stockout days are left out of training, because their zero sales are not zero demand.
3. **Backtest.** Three rolling 28-day windows, scored with the official M5 WRMSSE against seasonal naive and a 28-day average. A test proves that no feature can see sales after the cutoff.
4. **Quantiles.** LightGBM quantile models for P50, P80, P90 and P95, scored on pinball loss and calibration. Baseline ranges come from each series' own past forecast errors.
5. **Replenishment simulation.** Daily review, 2-day lead time, order up to the summed quantile over 3 days, with unmet demand lost. Reports fill rate, stockout days and days of cover by category and ordering level.

Decisions, caveats and every number: [reports/results.md](reports/results.md). Charts: [01_eda](notebooks/01_eda.ipynb) and [02_results](notebooks/02_results.ipynb).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/forecast/` | Pipeline: `data`, `eda`, `features`, `models`, `metrics`, `backtest`, `quantiles`, `simulate` |
| `configs/config.yaml` | Every setting: cutoffs, features, model parameters, quantiles, lead time |
| `tests/` | 41 tests, including the no-leakage proof and stock bookkeeping checks |
| `notebooks/` | Read saved outputs and draw charts only |
| `reports/` | Write-up and figures |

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
