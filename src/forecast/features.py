"""Milestone 3: features for a direct 28-day forecast.

Leakage guard: before any feature is computed, every sale after the fold's
cutoff is overwritten with 0. Features are therefore a function of data up to
the cutoff only, by construction. tests/test_features.py proves it by changing
post-cutoff sales and checking that no feature value moves.

All sales lags are >= 28 days, so one model covers the whole 28-day horizon
without feeding its own forecasts back in (no recursion, no error build-up).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecast.config import Features

ID_FEATURES = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
CAL_FEATURES = ["wday", "month", "week", "mday", "event_type_1", "event_name_1", "snap"]
PRICE_FEATURES = ["sell_price", "price_rel", "price_change_7", "promo"]


def feature_names(cfg: Features) -> list[str]:
    lags = [f"lag_{k}" for k in cfg.lags]
    rolls = [f"r{stat}_{w}" for w in cfg.rolling_windows for stat in ("mean", "std")]
    return ID_FEATURES + CAL_FEATURES + PRICE_FEATURES + lags + rolls


def _positions(ids: pd.Series) -> np.ndarray:
    """0-based day position within each series (rows ordered by series then day, no gaps)."""
    codes = ids.cat.codes.to_numpy() if hasattr(ids, "cat") else pd.factorize(ids)[0]
    n = len(codes)
    boundary = np.ones(n, dtype=bool)
    boundary[1:] = codes[1:] != codes[:-1]
    idx = np.arange(n)
    return idx - np.maximum.accumulate(np.where(boundary, idx, 0))


def _lag(values: np.ndarray, pos: np.ndarray, k: int) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=np.float64)
    ok = pos >= k
    src = np.flatnonzero(ok) - k
    out[ok] = values[src]
    return out


def _rolling(values: np.ndarray, pos: np.ndarray, shift: int, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std of values over days [t-shift-window+1, t-shift], within the series (prefix sums)."""
    n = len(values)
    c1 = np.concatenate([[0.0], np.cumsum(values)])
    c2 = np.concatenate([[0.0], np.cumsum(values * values)])
    mean = np.full(n, np.nan)
    std = np.full(n, np.nan)
    ok = pos >= shift + window - 1
    i = np.flatnonzero(ok)
    hi, lo = i - shift + 1, i - shift - window + 1
    m = (c1[hi] - c1[lo]) / window
    v = np.clip((c2[hi] - c2[lo]) / window - m * m, 0, None)
    mean[ok], std[ok] = m, np.sqrt(v)
    return mean, std


def build_features(long: pd.DataFrame, cutoff: int, horizon: int, cfg: Features) -> pd.DataFrame:
    """Feature frame for one fold: rows with d <= cutoff + horizon, features using data <= cutoff only.

    `long` must be ordered by series then day with no gaps (as written by data.py).
    The returned frame keeps `sales` (the real target, for training rows and scoring)
    and `oos_flag` untouched; features never read them for days after the cutoff.
    """
    df = long.loc[long["d"] <= cutoff + horizon].reset_index(drop=True)
    pos = _positions(df["id"])
    d = df["d"].to_numpy()
    known = d <= cutoff

    # Leakage guard: the only sales series features ever see has zeros after the cutoff.
    s = np.where(known, df["sales"].to_numpy().astype(np.float64), 0.0)

    feats: dict[str, object] = {}
    for k in cfg.lags:
        if k < horizon:
            raise ValueError(f"lag {k} < horizon {horizon} would need recursive forecasting")
        feats[f"lag_{k}"] = _lag(s, pos, k).astype(np.float32)
    if cfg.rolling_shift < horizon:
        raise ValueError("rolling_shift must be >= horizon")
    for w in cfg.rolling_windows:
        m, sd = _rolling(s, pos, cfg.rolling_shift, w)
        feats[f"rmean_{w}"] = m.astype(np.float32)
        feats[f"rstd_{w}"] = sd.astype(np.float32)

    # Prices are set by the retailer in advance, so the price on a forecast day is known
    # (M5 treats it as a known input). Its reference level uses only prices up to the cutoff.
    price = df["sell_price"].to_numpy().astype(np.float64)
    ref = pd.Series(np.where(known, price, np.nan)).groupby(df["id"].to_numpy()).transform("mean").to_numpy()
    feats["sell_price"] = price.astype(np.float32)
    feats["price_rel"] = (price / ref).astype(np.float32)
    feats["price_change_7"] = (price / _lag(price, pos, 7) - 1.0).astype(np.float32)
    feats["promo"] = (feats["price_rel"] < 0.95).astype(np.int8)  # >= 5% below its usual price

    date = pd.to_datetime(df["date"])
    feats["wday"] = df["wday"].to_numpy().astype(np.int8)
    feats["month"] = df["month"].to_numpy().astype(np.int8)
    feats["week"] = date.dt.isocalendar().week.to_numpy().astype(np.int8)
    feats["mday"] = date.dt.day.to_numpy().astype(np.int8)  # SNAP and paydays fall early in the month
    feats["snap"] = df["snap"].to_numpy().astype(np.int8)

    out = df[["id", "d", "sales", "oos_flag", *ID_FEATURES, "event_type_1", "event_name_1"]].copy()
    for c in ID_FEATURES + ["event_type_1", "event_name_1"]:
        out[c] = out[c].astype("category")
    for k, v in feats.items():
        out[k] = v
    return out
