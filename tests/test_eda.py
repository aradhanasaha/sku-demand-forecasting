"""Milestone 2 tests: demand classes, series stats, stockout runs, elasticity recovery."""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecast.config import Eda
from forecast.eda import (
    classify_demand,
    oos_run_lengths,
    price_elasticity,
    series_demand_stats,
)

RULE = Eda(adi_threshold=1.32, cv2_threshold=0.49, event_window_weeks=4, fe_iterations=10, short_run_max_days=28)


def long_frame(sales: dict[str, list[int]], oos: dict[str, list[int]] | None = None) -> pd.DataFrame:
    rows = []
    for sid, vals in sales.items():
        flags = (oos or {}).get(sid, [0] * len(vals))
        for i, (v, f) in enumerate(zip(vals, flags)):
            rows.append({"id": sid, "item_id": sid, "dept_id": "D", "cat_id": "FOODS", "store_id": "S",
                         "d": i + 1, "sales": v, "oos_flag": f})
    df = pd.DataFrame(rows)
    for c in ["id", "item_id", "dept_id", "cat_id", "store_id"]:
        df[c] = df[c].astype("category")
    return df


def test_classify_four_quadrants():
    adi = pd.Series([1.0, 1.0, 2.0, 2.0, np.nan])
    cv2 = pd.Series([0.1, 1.0, 0.1, 1.0, np.nan])
    assert classify_demand(adi, cv2, RULE).astype(str).tolist() == [
        "smooth", "erratic", "intermittent", "lumpy", "unknown"
    ]


def test_series_stats_adi_cv2_and_oos_exclusion():
    # A: sells 2 every other day -> ADI 2, CV2 0. Last 4 days are flagged stockouts and excluded.
    df = long_frame({"A": [2, 0, 2, 0, 2, 0, 0, 0, 0, 0]}, {"A": [0] * 6 + [1] * 4})
    s = series_demand_stats(df).iloc[0]
    assert s["n_days"] == 6 and s["n_nonzero"] == 3
    assert s["adi"] == 2.0 and s["cv2"] == 0.0
    assert s["oos_days"] == 4 and s["mean_daily"] == 1.0
    assert s["hidden_units_est"] == 4.0


def test_cv2_of_varying_sizes():
    s = series_demand_stats(long_frame({"A": [1, 3, 1, 3]})).iloc[0]
    assert np.isclose(s["cv2"], 0.25)  # mean 2, var 1 -> 1/4


def test_oos_run_lengths_split_by_series():
    df = long_frame({"A": [0] * 5, "B": [0] * 5}, {"A": [0, 1, 1, 0, 1], "B": [1, 1, 1, 0, 0]})
    runs = oos_run_lengths(df)
    assert runs["run_days"].tolist() == [2, 1, 3]


def test_elasticity_recovers_known_slope():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        base = rng.uniform(1, 3)
        for wk in range(40):
            price = np.exp(rng.normal(0, 0.15)) * 3.0
            units = np.exp(np.log(base * 20) - 1.5 * np.log(price) + rng.normal(0, 0.05))
            rows.append({"id": f"s{i}", "wm_yr_wk": wk, "dept_id": "D", "store_id": "S",
                         "units": units, "price": price})
    w = pd.DataFrame(rows)
    for c in ["id", "dept_id", "store_id"]:
        w[c] = w[c].astype("category")
    est = price_elasticity(w, iters=10).iloc[0]
    assert abs(est["elasticity"] - (-1.5)) < 0.05
