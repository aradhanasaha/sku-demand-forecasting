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
