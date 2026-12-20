"""No-leakage proof: features for a fold must not change when post-cutoff sales change."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecast.backtest import prepare_store_fold
from forecast.config import Features, load_config
from forecast.features import build_features, feature_names

FEAT = Features(lags=[28, 35, 42, 49, 56], rolling_windows=[7, 28, 56], rolling_shift=28)
CUTOFF, H = 150, 28


def synthetic_long(n_days: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for item, start in [("A", 1), ("B", 40)]:  # B launches later: shorter history
        d = np.arange(start, n_days + 1)
        sales = rng.poisson(3, len(d))
        sales[:1] = max(sales[0], 1)
        frames.append(pd.DataFrame({
            "id": f"{item}_CA_1_evaluation", "item_id": item, "dept_id": "FOODS_1", "cat_id": "FOODS",
            "store_id": "CA_1", "state_id": "CA", "d": d.astype(np.int16),
            "date": pd.Timestamp("2011-01-28") + pd.to_timedelta(d, unit="D"),
            "wday": ((d - 1) % 7 + 1).astype(np.int8), "month": np.int8(1), "year": np.int16(2011),
            "wm_yr_wk": (11100 + (d - 1) // 7).astype(np.int16),
            "event_name_1": None, "event_type_1": None, "snap": (d % 30 < 10).astype(np.int8),
            "sell_price": np.where(d % 50 < 5, 1.5, 2.0).astype(np.float32),
            "sales": sales.astype(np.int16), "oos_flag": np.int8(0),
        }))
    df = pd.concat(frames, ignore_index=True)
    for c in ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "event_name_1", "event_type_1"]:
        df[c] = df[c].astype("category")
    return df


def scramble_future(long: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    out = long.copy()
    future = out["d"] > cutoff
    out.loc[future, "sales"] = np.int16(999)
    out.loc[future, "oos_flag"] = np.int8(1)
    return out


def test_features_ignore_post_cutoff_sales():
    long = synthetic_long()
    a = build_features(long, CUTOFF, H, FEAT)
    b = build_features(scramble_future(long, CUTOFF), CUTOFF, H, FEAT)
    for c in feature_names(FEAT):
        pd.testing.assert_series_equal(a[c], b[c], check_names=False, obj=c)


def test_no_rows_past_horizon_and_lag_alignment():
    long = synthetic_long()
    fe = build_features(long, CUTOFF, H, FEAT)
    assert fe["d"].max() == CUTOFF + H
    a = long[long["item_id"] == "A"].set_index("d")["sales"]
    row = fe[(fe["item_id"] == "A") & (fe["d"] == CUTOFF + H)].iloc[0]
    assert row["lag_28"] == a[CUTOFF]                       # last known day
    assert np.isclose(row["rmean_7"], a.loc[CUTOFF - 6 : CUTOFF].mean())


def test_lag_shorter_than_horizon_is_rejected():
    with pytest.raises(ValueError):
        build_features(synthetic_long(), CUTOFF, H, Features(lags=[7], rolling_windows=[7], rolling_shift=28))


def test_lags_do_not_cross_series_boundary():
    fe = build_features(synthetic_long(), CUTOFF, H, FEAT)
    b = fe[fe["item_id"] == "B"]
    assert b["lag_28"].iloc[:28].isna().all()   # B's first 28 days have no 28-day-old sale of its own


def test_fold_preparation_is_leak_free():
    """Full fold prep, including the recomputed stockout flag, ignores the future."""
    cfg = load_config()
    long = synthetic_long(n_days=200)
    a = prepare_store_fold(long, CUTOFF, cfg)
    b = prepare_store_fold(scramble_future(long, CUTOFF), CUTOFF, cfg)
    hist = a["d"] <= CUTOFF
    assert (a.loc[hist, "oos_flag"].to_numpy() == b.loc[hist, "oos_flag"].to_numpy()).all()
    for c in feature_names(cfg.features):
        pd.testing.assert_series_equal(a[c], b[c], check_names=False, obj=c)
