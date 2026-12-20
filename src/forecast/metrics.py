"""Forecast accuracy metrics: RMSSE and the official M5 WRMSSE.

RMSSE (root mean squared scaled error) divides a series' forecast error by the
error a one-day naive forecast made in-sample on that series. A score of 1.0
means "as bad as yesterday's sales"; below 1 is better. Scaling makes errors on
a 0.3 unit/day item comparable with a 30 unit/day item.

WRMSSE averages RMSSE over the 12 M5 aggregation levels (total, state, store,
category, department, their crosses, and item-level), weighting each series by
its dollar sales in the 28 days before the forecast. So it rewards getting the
valuable series right and staying coherent when forecasts are summed up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

LEVELS: list[list[str]] = [
    [],
    ["state_id"],
    ["store_id"],
    ["cat_id"],
    ["dept_id"],
    ["state_id", "cat_id"],
    ["state_id", "dept_id"],
    ["store_id", "cat_id"],
    ["store_id", "dept_id"],
    ["item_id"],
    ["item_id", "state_id"],
    ["item_id", "store_id"],
]


def level_name(cols: list[str]) -> str:
    return "total" if not cols else " x ".join(c.removesuffix("_id") for c in cols)


def rmsse_scale(train: np.ndarray, chunk_rows: int = 2000) -> np.ndarray:
    """Mean squared one-day naive error per row, counted from each row's first non-zero day (M5 rule).

    Works in row chunks so the 30,490 x 1,913 matrix never needs several full-size copies in memory.
    """
    out = np.full(len(train), np.nan)
    for lo in range(0, len(train), chunk_rows):
        t = np.asarray(train[lo : lo + chunk_rows], dtype=np.float64)
        nz = t != 0
        first = np.where(nz.any(axis=1), nz.argmax(axis=1), t.shape[1])
        diff2 = np.diff(t, axis=1) ** 2
        diff2[np.arange(t.shape[1] - 1)[None, :] < first[:, None]] = 0.0
        count = np.clip(t.shape[1] - 1 - first, 0, None)
        ok = count > 0
        out[lo : lo + chunk_rows][ok] = diff2.sum(axis=1)[ok] / count[ok]
    return out


def rmsse(actual: np.ndarray, pred: np.ndarray, scale: np.ndarray) -> np.ndarray:
    mse = np.mean((np.asarray(actual, np.float64) - np.asarray(pred, np.float64)) ** 2, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(scale > 0, np.sqrt(mse / scale), np.nan)


def _agg_matrix(hier: pd.DataFrame, cols: list[str]) -> tuple[sparse.csr_matrix, pd.DataFrame]:
    n = len(hier)
    if cols:
        codes = hier.groupby(cols, sort=True, observed=True).ngroup().to_numpy()
        labels = hier[cols].drop_duplicates().sort_values(cols).reset_index(drop=True)
    else:
        codes = np.zeros(n, dtype=np.int64)
        labels = pd.DataFrame(index=[0])
    g = sparse.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(codes.max() + 1, n))
    return g, labels


@dataclass
class Evaluation:
    wrmsse: dict[str, float]                 # model -> WRMSSE
    by_level: pd.DataFrame                   # level x model
    series: pd.DataFrame                     # level-12 rows: ids, weight, rmsse_<model>
    groups: dict[str, pd.DataFrame]          # level name -> per-group rmsse/weight table


def evaluate(
    hier: pd.DataFrame,
    train: np.ndarray,
    actual: np.ndarray,
    dollars: np.ndarray,
    preds: dict[str, np.ndarray],
) -> Evaluation:
    """WRMSSE for several models sharing the same history, actuals and weights.

    hier:    one row per bottom-level series (item x store), columns item_id .. state_id
    train:   (n_series, T) daily sales up to and including the cutoff
    actual:  (n_series, H) sales in the forecast window
    dollars: (n_series,) dollar sales over the 28 days up to the cutoff (weights)
    preds:   model name -> (n_series, H) forecasts
    """
    rows, groups = [], {}
    level_scores = {m: [] for m in preds}
    series = None
    for cols in LEVELS:
        g, labels = _agg_matrix(hier, cols)
        tr, ac = g @ train, g @ actual
        w = g @ dollars
        w = w / w.sum()
        scale = rmsse_scale(tr)
        tab = labels.copy()
        tab["weight"] = w
        row = {"level": level_name(cols)}
        for m, p in preds.items():
            r = rmsse(ac, g @ p, scale)
            tab[f"rmsse_{m}"] = r
            score = float(np.nansum(w * r))
            row[m] = score
            level_scores[m].append(score)
        rows.append(row)
        groups[level_name(cols)] = tab
        if cols == ["item_id", "store_id"]:
            series = tab
    by_level = pd.DataFrame(rows)
    return Evaluation(
        wrmsse={m: float(np.mean(v)) for m, v in level_scores.items()},
        by_level=by_level,
        series=series,
        groups=groups,
    )


def weighted_rmsse_by(series: pd.DataFrame, key: pd.Series, models: list[str]) -> pd.DataFrame:
    """Dollar-weighted mean of series-level RMSSE within each group of `key` (e.g. category, demand class)."""
    df = series.assign(_key=key.to_numpy())
    out = {}
    for m in models:
        col = f"rmsse_{m}"
        ok = df[col].notna()
        out[m] = df[ok].groupby("_key").apply(lambda x: np.average(x[col], weights=x["weight"]) if x["weight"].sum() > 0 else np.nan)
    return pd.DataFrame(out)


def pinball(actual: np.ndarray, q: np.ndarray, alpha: float) -> float:
    """Mean pinball loss in units. Each unit of under-forecast costs alpha, each unit over costs 1 - alpha."""
    e = np.asarray(actual, np.float64) - np.asarray(q, np.float64)
    return float(np.mean(np.maximum(alpha * e, (alpha - 1) * e)))


def calibration(actual: np.ndarray, q: np.ndarray) -> tuple[float, float]:
    """Share of days with sales strictly below, and at or below, the forecast quantile."""
    return float(np.mean(actual < q)), float(np.mean(actual <= q))
