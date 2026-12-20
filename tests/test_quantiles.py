"""Quantile forecasts: metric hand checks, crossing fix, leak-free baseline quantiles, small model fit."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from forecast.config import load_config
from forecast.metrics import calibration, pinball
from forecast.models import moving_average, seasonal_naive
from forecast.quantiles import baseline_quantiles, col, fit_quantiles, fix_crossing, score


def test_pinball_hand_values():
    assert np.isclose(pinball(np.array([10.0]), np.array([8.0]), 0.9), 1.8)   # 2 short x 0.9
    assert np.isclose(pinball(np.array([8.0]), np.array([10.0]), 0.9), 0.2)   # 2 over x 0.1


def test_calibration_separates_below_from_at_or_below():
    below, at_or_below = calibration(np.array([0, 0, 1, 3]), np.array([0, 0, 1, 2.0]))
    assert below == 0.0 and at_or_below == 0.75


def test_fix_crossing_sorts_and_flags():
    q, crossed = fix_crossing(np.array([[1.0, 2, 3], [1.0, 3, 2]]))
    assert q.tolist() == [[1, 2, 3], [1, 2, 3]] and crossed.tolist() == [False, True]


def test_sorting_never_raises_total_pinball():
    rng = np.random.default_rng(0)
    y, q = rng.poisson(2, 500), rng.uniform(0, 6, (500, 3))
    s, _ = fix_crossing(q)
    alphas = [0.5, 0.8, 0.95]
    total = lambda z: sum(pinball(y, z[:, j], a) for j, a in enumerate(alphas))  # noqa: E731
    assert total(s) <= total(q)


def test_baseline_quantiles_constant_series_has_no_spread():
    for fn in (seasonal_naive, moving_average):
        q = baseline_quantiles(np.full((2, 200), 4.0), 28, [0.5, 0.95], 3, fn)
        assert q.shape == (2, 28, 2) and np.allclose(q, 4.0)


def test_baseline_quantiles_roughly_calibrated_and_ordered():
    x = np.random.default_rng(1).poisson(10, (300, 400)).astype(float)
    q = baseline_quantiles(x[:, :372], 28, [0.5, 0.9], 6, moving_average)
    assert (np.diff(q, axis=-1) >= 0).all()
    assert abs(np.mean(x[:, 372:] <= q[:, :, 1]) - 0.9) < 0.04


def test_fit_quantiles_orders_levels():
    cfg = load_config()
    cfg = replace(cfg, model=replace(cfg.model, num_boost_round=60, early_stopping_rounds=20))
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"d": np.repeat(np.arange(1, 201), 30), "x": rng.uniform(0, 1, 6000)})
    df["sales"] = rng.poisson(20 + 10 * df["x"])
    boosters, log = fit_quantiles(df, ["x"], cfg, [0.5, 0.9])
    p50, p90 = (b.predict(df[["x"]]) for b in boosters)
    assert p90.mean() > p50.mean() and len(log) == 2
    assert abs(np.mean(df["sales"] <= p90) - 0.9) < 0.05


def test_score_can_leave_out_stockout_days():
    df = pd.DataFrame({"fold": 1, "cat_id": "FOODS", "actual": [0, 2.0], "oos": [1, 0]})
    for m in ("snaive", "ma28", "lgb"):
        df[col(m, 0.9)] = 1.0
    _, cal = score(df, [0.9])
    c = cal.query("by == 'overall' and model == 'lgb'").set_index("days")["at_or_below"]
    assert c["all"] == 0.5 and c["no_stockout"] == 0.0
