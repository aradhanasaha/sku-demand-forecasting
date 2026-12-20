"""Metric correctness on hand-checkable cases, plus baseline sanity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecast.metrics import evaluate, rmsse, rmsse_scale
from forecast.models import moving_average, seasonal_naive


def hier2() -> pd.DataFrame:
    return pd.DataFrame({
        "id": ["A_CA_1_evaluation", "B_CA_1_evaluation"], "item_id": ["A", "B"], "dept_id": ["F_1", "F_1"],
        "cat_id": ["F", "F"], "store_id": ["CA_1", "CA_1"], "state_id": ["CA", "CA"],
    })


def test_scale_starts_at_first_sale():
    # diffs from first non-zero day: (3-1)^2=4, (2-3)^2=1 -> mean 2.5; leading zeros ignored
    assert np.isclose(rmsse_scale(np.array([[0, 0, 1, 3, 2]]))[0], 2.5)


def test_rmsse_hand_value():
    scale = np.array([2.5])
    r = rmsse(np.array([[1.0, 2.0]]), np.array([[2.0, 4.0]]), scale)  # mse (1+4)/2 = 2.5
    assert np.isclose(r[0], 1.0)


def test_perfect_forecast_scores_zero():
    train = np.array([[1, 2, 0, 3, 1], [0, 1, 1, 2, 2]], dtype=float)
    actual = np.array([[2, 1], [1, 3]], dtype=float)
    ev = evaluate(hier2(), train, actual, np.array([10.0, 5.0]), {"perfect": actual.copy()})
    assert ev.wrmsse["perfect"] == 0.0


def test_wrmsse_single_series_equals_its_rmsse():
    h = hier2().iloc[:1].reset_index(drop=True)
    train = np.array([[0, 0, 1, 3, 2]], dtype=float)
    actual, pred = np.array([[1.0, 2.0]]), np.array([[2.0, 4.0]])
    ev = evaluate(h, train, actual, np.array([1.0]), {"m": pred})
    assert np.isclose(ev.wrmsse["m"], 1.0)  # every level is the same single series
    assert len(ev.by_level) == 12


def test_errors_that_cancel_in_aggregate_score_lower_at_top_levels():
    train = np.array([[1, 2, 1, 2], [2, 1, 2, 1]], dtype=float)
    actual = np.array([[2.0], [1.0]])
    pred = np.array([[1.0], [2.0]])  # each series off by 1, total exactly right
    ev = evaluate(hier2(), train, actual, np.array([1.0, 1.0]), {"m": pred})
    lv = ev.by_level.set_index("level")["m"]
    assert lv["total"] == 0.0 and lv["item x store"] > 0


def test_baselines():
    train = np.arange(1, 15, dtype=float)[None, :]  # days 1..14
    sn = seasonal_naive(train, 10)
    assert sn[0].tolist() == [8, 9, 10, 11, 12, 13, 14, 8, 9, 10]
    assert np.allclose(moving_average(train, 3, window=4), 12.5)
