"""Milestone 1 tests on tiny synthetic data (no Kaggle download needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecast.config import Stockout
from forecast.data import (
    drop_leading_zeros,
    flag_stockouts,
    join_calendar,
    join_prices,
    melt_sales,
)

RULE = Stockout(min_run_days=7, min_recent_mean=1.0, recent_window=28)


def make_wide(series: dict[str, list[int]], store: str = "CA_1", state: str = "CA") -> pd.DataFrame:
    n_days = len(next(iter(series.values())))
    rows = []
    for sid, sales in series.items():
        row = {
            "id": f"{sid}_{store}_evaluation",
            "item_id": sid,
            "dept_id": "FOODS_1",
            "cat_id": "FOODS",
            "store_id": store,
            "state_id": state,
        }
        row.update({f"d_{i + 1}": v for i, v in enumerate(sales)})
        rows.append(row)
    wide = pd.DataFrame(rows)
    for c in ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]:
        wide[c] = wide[c].astype("category")
    for i in range(n_days):
        wide[f"d_{i + 1}"] = wide[f"d_{i + 1}"].astype(np.int16)
    return wide


def oos_for(sales: list[int]) -> np.ndarray:
    long = melt_sales(make_wide({"A": sales}))
    return flag_stockouts(long, RULE)["oos_flag"].to_numpy()


# ---------------------------------------------------------------- melt
def test_melt_keeps_every_cell_and_order():
    wide = make_wide({"A": [0, 1, 2], "B": [3, 0, 5]})
    long = melt_sales(wide)
    assert len(long) == 2 * 3
    assert long["sales"].tolist() == [0, 1, 2, 3, 0, 5]
    assert long["d"].tolist() == [1, 2, 3, 1, 2, 3]
    assert long["item_id"].astype(str).tolist() == ["A"] * 3 + ["B"] * 3


def test_melt_dtypes_are_downcast():
    long = melt_sales(make_wide({"A": [1, 2], "B": [0, 1]}))
    assert long["sales"].dtype == np.int16
    assert long["d"].dtype == np.int16
    for c in ["id", "item_id", "store_id", "cat_id"]:
        assert isinstance(long[c].dtype, pd.CategoricalDtype)


# ---------------------------------------------------------------- leading zeros
def test_leading_zeros_dropped_but_later_zeros_kept():
    long = melt_sales(make_wide({"A": [0, 0, 3, 0, 1], "B": [2, 0, 0, 0, 0], "C": [0, 0, 0, 0, 0]}))
    out = drop_leading_zeros(long)
    a = out[out["item_id"] == "A"]
    assert a["d"].tolist() == [3, 4, 5]
    assert a["sales"].tolist() == [3, 0, 1]
    assert len(out[out["item_id"] == "B"]) == 5
    assert len(out[out["item_id"] == "C"]) == 0  # never sold: removed
    assert out.groupby("id", observed=True)["sales"].first().gt(0).all()


# ---------------------------------------------------------------- stockout flag
def test_seven_zero_run_after_steady_sales_is_flagged():
    sales = [2] * 28 + [0] * 7 + [2] * 3
    flag = oos_for(sales)
    assert flag[28:35].tolist() == [1] * 7
    assert flag[:28].sum() == 0 and flag[35:].sum() == 0


def test_six_zero_run_is_not_flagged():
    assert oos_for([2] * 28 + [0] * 6 + [2] * 3).sum() == 0


def test_low_mean_series_is_not_flagged():
    # mean before the run = 0.5/day, below the 1.0 threshold
    assert oos_for([1, 0] * 14 + [0] * 10 + [1]).sum() == 0


def test_run_without_full_history_is_not_flagged():
    assert oos_for([5] * 10 + [0] * 10).sum() == 0


def test_flag_is_per_series_no_bleed_across_boundary():
    # A ends in zeros; B starts with sales. A's prior mean must not use B's rows and vice versa.
    wide = make_wide({"A": [3] * 28 + [0] * 7, "B": [0] * 7 + [3] * 28})
    out = flag_stockouts(melt_sales(wide), RULE)
    a = out[out["item_id"] == "A"]["oos_flag"].to_numpy()
    b = out[out["item_id"] == "B"]["oos_flag"].to_numpy()
    assert a[28:].tolist() == [1] * 7
    assert b.sum() == 0  # B's zeros have no history before them


def test_flag_rejects_unordered_input():
    long = melt_sales(make_wide({"A": [1] * 40}))
    with pytest.raises(ValueError):
        flag_stockouts(long.iloc[::-1].reset_index(drop=True), RULE)


# ---------------------------------------------------------------- joins
def test_join_calendar_and_prices():
    long = melt_sales(make_wide({"A": [1, 2, 3]}))
    cal = pd.DataFrame(
        {
            "date": pd.date_range("2011-01-29", periods=3),
            "wm_yr_wk": np.array([11101, 11101, 11102], dtype=np.int16),
            "wday": np.array([1, 2, 3], dtype=np.int8),
            "month": np.array([1, 1, 1], dtype=np.int8),
            "year": np.array([2011] * 3, dtype=np.int16),
            "event_name_1": pd.Categorical([None, "SuperBowl", None]),
            "event_type_1": pd.Categorical([None, "Sporting", None]),
            "snap_CA": np.array([0, 1, 0], dtype=np.int8),
            "snap_TX": np.array([1, 1, 1], dtype=np.int8),
        }
    )
    out = join_calendar(long, cal)
    assert out["snap"].tolist() == [0, 1, 0]  # CA column, not TX
    assert out["event_name_1"].astype(object).tolist()[1] == "SuperBowl"

    prices = pd.DataFrame(
        {
            "store_id": ["CA_1"],
            "item_id": ["A"],
            "wm_yr_wk": np.array([11101], dtype=np.int16),
            "sell_price": np.array([2.5], dtype=np.float32),
        }
    )
    out = join_prices(out, prices)
    assert len(out) == 3
    assert out["sell_price"].dtype == np.float32
    assert out["sell_price"].iloc[:2].tolist() == [2.5, 2.5]
    assert np.isnan(out["sell_price"].iloc[2])  # week without a price stays NaN
