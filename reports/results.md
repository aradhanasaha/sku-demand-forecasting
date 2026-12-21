# Results

Every number here comes from code that ran. Notes are added at the end of each milestone.

## Milestone 1: Data ready

Built with `python -m forecast data` (full run: 493 s on a 16 GB laptop, one store at a time).

| Check | Value |
| --- | --- |
| Item-store series | 30,490 (all sold at least once) |
| Rows after melt | 59,181,090 (30,490 series x 1,941 days) |
| Rows after dropping leading zeros | 46,796,220 (20.9% removed) |
| Date range | 2011-01-29 to 2016-05-22 |
| Zero-sales share of remaining days | 59.5% |
| Days with no sell price | 0 |
| Days flagged as probable stockout | 2,349,418 (5.02% of series-days) |
| Stockout share, FOODS | 7.86% of 21,760,093 days |
| Stockout share, HOUSEHOLD | 2.76% of 16,254,201 days |
| Stockout share, HOBBIES | 2.18% of 8,781,926 days |
| Output size | 402 MB Parquet, partitioned by store |

**What this says**

- Demand is very intermittent. Even after removing pre-launch zeros, 59.5% of item-days sell nothing. This supports a Tweedie objective in Milestone 3.
- About 1 in 20 series-days looks like a stockout, not zero demand. FOODS is hit hardest (7.86%), about 3 times HOUSEHOLD and HOBBIES. If these days stayed in training as zero demand, the model would under-forecast fast movers, most of all in FOODS.
- No day has a missing price once leading zeros are dropped. In M5, an item's price history starts in the week it is first stocked, so every day from its first sale onward has a price.

**Decisions**

- Leading zeros: days before an item's first sale are dropped. The item was not in the catalogue yet, so those zeros are not demand.
- Probable stockouts (`oos_flag`): a run of 7 or more zero-sales days, in a series that sold at least 1 unit/day on average over the 28 days before the run started. A steady seller that goes quiet for a week is more likely off the shelf than unwanted. If a series has fewer than 28 days of history before the run, the run is not flagged.
- Missing prices: days with no sell price are kept with a blank price (item not on sale that week).
- The stored `oos_flag` uses the full history and is for EDA only. The backtest recomputes it per fold on data up to the cutoff, so no future days leak in.

## Milestone 2: EDA

Built with `python -m forecast eda` (150 s, one store at a time). Tables are in `outputs/eda/`. Charts and full answers are in `notebooks/01_eda.ipynb`.

**1. How intermittent is demand?** Very. 69.4% of 30,490 series are intermittent and 15.4% lumpy (Syntetos-Boylan, ADI 1.32 / CV² 0.49, stockout days excluded). Only 9.5% are smooth. The median series sells nothing on 48.4% of days in FOODS, 68.9% in HOUSEHOLD and 77.5% in HOBBIES. Decision: Tweedie objective, and error reported per demand class.

![Demand classes](figures/eda_1_intermittency.png)

**2. What drives it?**

| Driver | Finding |
| --- | --- |
| Weekday | Saturday +20 to 27% vs an average day, Sunday +11 to 22%, Tuesday to Thursday -10 to -15% |
| SNAP days | FOODS +18% (CA 11%, TX 15%, WI 29%), HOUSEHOLD +4%, HOBBIES +3% |
| Price elasticity | FOODS_1 -0.91, other departments -0.34 to -0.53, all with 95% CIs below zero |
| Events | Mostly lower same-day sales: Christmas -100% (closed), Thanksgiving -37%, New Year -19%. Labor Day +22% |
| Trend | Units per active series fall 2011 to 2015 as the catalogue grows, then recover in 2016 |

Decision: weekday, state-level SNAP, relative price and event type go into the features. State is a feature because the SNAP effect differs by state.

Caveats: elasticity uses only full weeks with at least one sale and no stockout day, so it describes items that are selling. SNAP days fall early in the month, so part of the lift may be a payday effect.

![Drivers](figures/eda_2_drivers.png)

**3. How big is the stockout problem?** 7.9% of FOODS series-days are flagged, against 2.8% HOUSEHOLD and 2.2% HOBBIES. 72.9% of FOODS series have at least one flagged run. Most flagged days (72.8%) sit in gaps longer than 28 days, which look like delisting or seasonal gaps, not empty shelves. Most runs are short, though: 59,931 short runs vs 15,877 long, median 10 days. Short stockouts (7 to 28 days) hide about 2.7% of units sold: 2.9% FOODS, 2.8% HOBBIES, 2.2% HOUSEHOLD. Counting the long gaps as lost sales would give 10.6%, an overstatement.

Decision: all flagged days are dropped from the training target in Milestone 3, with the flag recomputed per fold. A comparison run keeps them as zeros to measure the bias.

![Stockouts](figures/eda_3_stockouts.png)

## Milestone 3: Point model beats baselines

Built with `python -m forecast train` (full run: 2 h 47 min on a 16 GB laptop with no GPU, peak memory 3.5 GB). Tables are in `outputs/backtest/`.

**LightGBM beats both baselines in every fold. Its WRMSSE is 32.7% below seasonal naive on average, against a target of 15%.** WRMSSE is the official M5 error score across 12 levels, from total sales down to one item in one store, weighted by dollar sales. Lower is better.

| Model | Fold 1 | Fold 2 | Fold 3 | Mean |
| --- | --- | --- | --- | --- |
| Seasonal naive (same weekday last week) | 0.889 | 0.923 | 0.870 | 0.894 |
| 28-day moving average | 1.050 | 1.097 | 1.082 | 1.077 |
| **LightGBM, stockout days dropped (main model)** | **0.666** | **0.587** | **0.552** | **0.602** |
| LightGBM, stockout days kept as zeros | 0.676 | 0.597 | 0.749 | 0.674 |
| Main model vs seasonal naive | -25.0% | -36.4% | -36.5% | -32.7% |

Each fold trains on days up to the cutoff (d_1857, d_1885, d_1913) and forecasts the next 28 days for all 30,490 series.

**Where the gain comes from**

| Level (mean of 3 folds) | Seasonal naive | 28-day average | LightGBM | LightGBM vs 28-day average |
| --- | --- | --- | --- | --- |
| Total sales | 0.692 | 1.151 | 0.404 | -64.9% |
| Store | 0.813 | 1.107 | 0.564 | -49.1% |
| Store x department | 0.966 | 1.108 | 0.675 | -39.1% |
| Item, all stores | 1.079 | 0.959 | 0.842 | -12.2% |
| Item x store | 1.116 | 0.875 | 0.844 | -3.5% |

The headline gain is mostly at store and department level, where weekday, SNAP and event patterns add up. For one item in one store, LightGBM is only 3.5% better than a 28-day average. At that level most of the daily movement is chance. Replenishment is decided at item-store level, so this is the reason Milestone 4 forecasts a range and not just one number.

**Item-store error by category and demand class** (dollar-weighted RMSSE, mean of 3 folds)

| Group | Seasonal naive | 28-day average | LightGBM | LightGBM vs 28-day average |
| --- | --- | --- | --- | --- |
| FOODS | 1.121 | 0.899 | 0.859 | -4.4% |
| HOUSEHOLD | 1.118 | 0.857 | 0.835 | -2.6% |
| HOBBIES | 1.089 | 0.809 | 0.798 | -1.4% |
| Smooth | 1.048 | 0.867 | 0.813 | -6.2% |
| Erratic | 1.151 | 0.946 | 0.910 | -3.8% |
| Lumpy | 1.195 | 0.940 | 0.913 | -2.9% |
| Intermittent | 1.136 | 0.847 | 0.833 | -1.7% |

The model helps most on smooth sellers and least on intermittent ones. LightGBM beats both baselines in all 10 stores. WI_2 is the hardest store (0.978).

**Does dropping stockout days help?** Yes, mainly in fold 3.

- Dropping flagged days scores better in all three folds. The gap is small in folds 1 and 2 (about 0.010) and large in fold 3 (0.197), so the size of the average benefit rests on one fold.
- Keeping them as zeros makes the model under-forecast units by 5.5% overall and 7.0% in FOODS. Dropping them gives a 2.7% over-forecast overall and 3.0% in FOODS.
- A small over-forecast is expected. The test window still contains stockout days that count as zero sales, while the model forecasts demand as if the item were on the shelf.
- In the one-store FOODS sample, keeping the zeros scored better on average (0.568 vs 0.607). The full run reverses that, so a sample run is for checking code, not for choosing a model.

**What the model uses** (share of error reduction, mean over stores and folds): 56-day average sales 45.1%, 28-day average sales 19.8%, item identity 16.3%, 56-day sales variability 12.9%. Weekday is 1.0%, and price, SNAP and events are each below 1%. Recent sales level dominates. These shares favour features that separate fast sellers from slow ones, so a low share does not mean weekday or SNAP is unimportant at store level.

**Decisions**

- One model per store, trained on all its items together. It fits in laptop memory and is how strong M5 entries were built. Items in a store share patterns, so slow sellers borrow signal from the rest.
- Tweedie objective: it is made for data with many zeros and a long right tail. 56% of item-days in the test windows sell nothing.
- All sales features are at least 28 days old, so one model covers the full horizon and never feeds on its own forecasts. The cost is that it cannot react to last week's sales.
- Training uses the last 730 days. The number of trees is picked on the last 28 days before the cutoff, then the model is refit on the full window. No setting was tuned on a test window.
- No leakage: sales after the cutoff are blanked before any feature is built, and stockout flags are recomputed per fold. `tests/test_features.py` changes future sales and checks that no feature moves.

**Caveats**

- Prices and events in the forecast window are treated as known, since a retailer sets them in advance.
- Scores are measured on recorded sales, not true demand. Days when an item was probably off the shelf count as zero.
- The three 28-day windows run from 29 February to 22 May 2016, so they do not test the holiday season.

## Milestone 4: Quantiles calibrated

Built with `python -m forecast quantiles`: 4 quantile models per store and fold, 120 models in all, peak memory 3.1 GB. The run took about 5 hours of computing. It took longer on the clock because the laptop went to sleep twice; checkpoints let it resume where it stopped. Tables are in `outputs/quantiles/`.

A quantile forecast answers a stocking question. P90 is the level that daily sales should stay at or below on 90% of days. Planners pick the level that matches the service they want.

**P80, P90 and P95 are calibrated within 1 point. P50 misses the 3-point target: sales are at or below it on 64.9% of days, not 50%.**

| Level | Days at or below the forecast | Days strictly below | Within 3 points? | Folds 1 / 2 / 3 (at or below) |
| --- | --- | --- | --- | --- |
| P50 | 64.9% | 39.7% | No | 66.1% / 65.2% / 63.4% |
| P80 | 80.7% | 79.1% | Yes | 81.4% / 81.1% / 79.7% |
| P90 | 89.0% | 88.9% | Yes | 89.4% / 89.3% / 88.3% |
| P95 | 94.2% | 94.2% | Yes | 94.3% / 94.4% / 94.0% |

**Why P50 misses.** Sales are whole units and 56% of item-days sell nothing. For an item that sells nothing on 70% of days, the honest median is 0, and sales are at or below 0 on 70% of days. No number can split such an item's days 50/50. For count data, a correct quantile has its level between the "strictly below" share and the "at or below" share. For P50, 50% sits inside that range (39.7% to 64.9%), so the miss comes from whole-unit sales, not a biased model. The target is still missed, and it is reported as missed. For replenishment this matters little: orders are set at P80 and above, where calibration holds.

**Pinball loss: LightGBM beats both baselines at every level in every fold.** Pinball loss is the average shortfall or excess in units, with shortfalls costed at the quantile level. Lower is better.

| Level | Seasonal naive | 28-day average | LightGBM | LightGBM vs 28-day average |
| --- | --- | --- | --- | --- |
| P50 | 0.616 | 0.502 | 0.486 | -3.3% |
| P80 | 0.516 | 0.464 | 0.444 | -4.1% |
| P90 | 0.360 | 0.335 | 0.317 | -5.3% |
| P95 | 0.233 | 0.221 | 0.208 | -6.2% |

The baseline ranges are already decent: a 28-day average plus each item's own past errors. LightGBM's lead is small at the median and grows toward P95. That matches Milestone 3: at item-store level the model knows only a little more than a recent average, but it describes the spread better.

**By category** (mean of 3 folds)

| Category | P50 at or below | P80 | P90 | P95 | P90 pinball vs 28-day average |
| --- | --- | --- | --- | --- | --- |
| FOODS | 59.4% | 79.5% | 88.7% | 94.0% | -6.3% |
| HOUSEHOLD | 68.0% | 81.4% | 89.2% | 94.4% | -4.5% |
| HOBBIES | 73.0% | 82.5% | 89.3% | 94.4% | -2.5% |

All three categories are within 1.5 points at P80 to P95. FOODS sits slightly low, so its P90 covers 88.7% of days, not 90%.

**By demand class**, smooth sellers gain most: P95 pinball is 12.0% below the 28-day average. Erratic items are the one case where LightGBM loses, by 0.7% at P50. They are in the median model's weakest spot: big, irregular orders. It still wins at P80 to P95.

**With likely stockout days left out.** Stockout days in the test window count as zero sales, which flatters coverage. Leaving them out lowers coverage by 0.1 to 1.0 points, for example P90 from 89.0% to 88.7% and FOODS P90 from 88.7% to 88.3%. The conclusions do not change. This test is lenient in the other direction too: flagged days are always zero, so dropping them removes only easy days.

**Decisions**

- One LightGBM per quantile with the quantile loss. Same features, training window, stockout rule and early stopping as the point model. Nothing was tuned on a test window.
- Crossing: before sorting, 6.0% to 6.9% of item-days had a lower level above a higher one, for example P90 above P95. The four values are sorted per item-day. Sorting never raises total pinball loss.
- Baseline ranges: each baseline is replayed on the six 28-day blocks before the cutoff (168 days). Its errors give each series its own spread, added to the baseline forecast. Only data up to the cutoff is used.

**Caveats**

- One model, P50 for WI_2 in fold 3, stopped at the 2,000-tree cap. It might have scored slightly better with more trees. The cap was not raised, because settings were fixed before the run.
- Coverage is measured on recorded sales. Where an item was off the shelf, true demand was higher, so real coverage of demand is a little lower than shown.

## Milestone 5: Replenishment simulation and recommendation

Built with `python -m forecast simulate` (23 s). Tables are in `outputs/simulation/`. Charts are in `notebooks/02_results.ipynb`.

**How the simulation works.** Each of the 30,490 item-stores is run through the three 28-day test windows as a store would run it. Every morning, orders placed 2 days earlier arrive. The store orders up to the chosen quantile summed over the next 3 days (today plus the 2-day lead time), minus stock on hand and on order, in whole units. Customers buy what is on the shelf. Demand that finds an empty shelf is lost. Every policy opens with the same stock: the P50 forecast for the first 3 days.

**Headline: with LightGBM P90 ordering, stores fill 95.3% of demand, run out on 2.5% of item-days and hold 4.1 days of cover. For the same fill rate, that is 13.3% less stock than the 28-day-average baseline needs.**

**Result by service level** (LightGBM, all categories, 3 windows pooled)

| Ordering level | Fill rate | Item-days with a stockout | Average stock per item | Days of cover |
| --- | --- | --- | --- | --- |
| P50 | 63.9% | 21.5% | 1.1 units | 0.8 |
| P80 | 90.1% | 5.6% | 3.6 units | 2.6 |
| P90 | 95.3% | 2.5% | 5.8 units | 4.1 |
| P95 | 97.1% | 1.5% | 8.0 units | 5.7 |

The P90 fill rate is 94.7% to 95.7% across the three windows, so the result is stable.

**Ordering level is not the fill rate.** A P90 policy fills 95.3% of demand, not 90%. Two reasons. Summing three daily P90s gives more than the P90 of the 3-day total, because three bad days rarely come together. And fill rate counts units, while calibration counts days. Planners should pick the level by the fill rate it achieves, from the table above, not by its name.

**Better forecasts mean less stock for the same service.** Stock needed to match LightGBM's fill rate, read off the baseline's curve:

| Category | At LightGBM P80 fill rate | At LightGBM P90 fill rate |
| --- | --- | --- |
| FOODS | 15.1% less stock | 14.7% less stock |
| HOUSEHOLD | 11.5% less stock | 10.2% less stock |
| HOBBIES | 12.0% less stock | 11.2% less stock |
| All | 13.9% less stock | 13.3% less stock |

P50 and P95 are left out of this table: LightGBM's fill rate there falls outside the baseline's range, so there is nothing to compare against without guessing.

![Fill rate vs stock](figures/results_3_fill_rate_vs_stock.png)

**The trade-off by category** (LightGBM)

| Category | P80 fill / cover | P90 fill / cover | P95 fill / cover | Cover per extra fill point, P80 to P90 | Cover per extra fill point, P90 to P95 |
| --- | --- | --- | --- | --- | --- |
| FOODS | 90.6% / 2.3 days | 95.4% / 3.7 days | 97.2% / 5.1 days | 0.28 days | 0.77 days |
| HOUSEHOLD | 90.6% / 2.9 days | 95.7% / 4.6 days | 97.3% / 6.4 days | 0.34 days | 1.11 days |
| HOBBIES | 84.9% / 3.4 days | 93.2% / 6.0 days | 95.9% / 8.8 days | 0.31 days | 1.06 days |

**Recommendation**

1. **Order at P90 in all three categories.** Moving from P80 to P90 adds about 5 fill-rate points (8 in HOBBIES) for about 0.3 days of cover per point. Moving from P90 to P95 adds less than 3 points and costs about 3 times as much stock per point. P90 is where the curve bends.
2. **FOODS: the data does not support holding it leaner.** FOODS is the cheapest category to serve well, at 0.77 days of cover per extra point from P90 to P95, because it sells fast. A leaner FOODS policy would only make sense for spoilage cost, which this data does not contain. That is a business judgement: for fresh items that keep less than about 4 days, P80 (90.6% fill, 2.3 days of cover) is the alternative.
3. **HOBBIES: P90 means 6 days of cover**, because the items sell slowly. If shelf space is tight, P80 gives 84.9% fill with 3.4 days.
4. **Use the LightGBM quantiles, not the simple baseline.** At P90 the gain is 10% to 15% less stock for the same service, or about 1 fill point more for the same stock.

**Caveats**

- Demand is recorded sales. When the shelf was empty in the real data, true demand was higher, so all fill rates here are a little optimistic. The comparison between models is fair, since they face the same demand.
- No costs are modelled: no holding cost, spoilage, order cost, pack sizes or shelf capacity. Stock is measured in units and days of cover only.
- The lead time is a fixed 2 days with every order delivered in full. Late or short deliveries would push the right level up.
- Each window is only 28 days, and every policy starts from the same P50 opening stock. Results in the first days depend on that start.
- The test windows run from 29 February to 22 May 2016. The holiday season is not tested.

## Resume bullets

- Built daily demand forecasts for 30,490 Walmart item-stores (M5, 46.8M rows) with per-store LightGBM; cut the WRMSSE accuracy score by 32.7% against a seasonal naive baseline, beating both baselines in all 3 backtest folds.
- Produced P50 to P95 quantile forecasts with P80, P90 and P95 calibrated within 1 point of target, and diagnosed why P50 cannot hit 50% on zero-heavy count data.
- Simulated daily replenishment with a 2-day lead time: P90 ordering filled 95.3% of demand with 4.1 days of cover, needing 13.3% less stock than a moving-average policy at the same fill rate.
- Detected probable stockout days (5.0% of item-days) and removed them from training. In the full backtest this improved accuracy in all 3 folds and turned a 5.5% under-forecast into a 2.7% over-forecast.
