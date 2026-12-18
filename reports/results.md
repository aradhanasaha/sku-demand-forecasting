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
