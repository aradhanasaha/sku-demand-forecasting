"""Inventory simulation: stock bookkeeping must balance, and the policy must behave as described."""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecast.simulate import kpis, matched_stock, simulate

RNG = np.random.default_rng(0)
D = RNG.poisson(2.0, (200, 28)).astype(float)
Q = np.full_like(D, 2.0)


def test_stock_never_negative_and_sales_never_exceed_demand():
    r = simulate(D, RNG.uniform(0, 5, D.shape), Q, lead_time=2)
    assert (r.on_hand >= 0).all() and (r.sold <= D).all() and (r.lost >= 0).all()
    assert np.allclose(r.sold + r.lost, D)


def test_units_balance():
    r = simulate(D, Q * 1.5, Q, lead_time=2)
    # opening stock + everything received - everything sold = closing stock
    assert np.allclose(r.start + r.received.sum(1) - r.sold.sum(1), r.on_hand[:, -1])


def test_orders_arrive_after_lead_time_and_none_land_after_window():
    r = simulate(D, Q, Q, lead_time=2)
    assert np.allclose(r.received[:, 2:], r.ordered[:, :-2])
    assert (r.received[:, :2] == 0).all() and (r.ordered[:, -2:] == 0).all()


def test_perfect_forecast_never_runs_out():
    r = simulate(D, D, D, lead_time=2)
    assert r.lost.sum() == 0


def test_order_up_to_arithmetic():
    d = np.array([[1.0, 1, 1, 1, 1, 1]])
    r = simulate(d, np.full_like(d, 2.0), np.full_like(d, 1.0), lead_time=2)
    assert r.start[0] == 3                      # P50 of 1/day over 3 days
    assert r.ordered[0, 0] == 3                 # target 6, holds 3, nothing on order
    assert r.ordered[0, 1] == 1                 # target 6, holds 2, 3 on order
    assert r.on_hand[0, 2] == 3                 # day 2: 1 left + 3 arrive - 1 sold


def test_higher_level_buys_more_fill_rate_and_more_stock():
    low = kpis(D, simulate(D, np.full_like(D, 1.5), Q, 2))
    high = kpis(D, simulate(D, np.full_like(D, 3.0), Q, 2))
    assert high["fill_rate"] > low["fill_rate"] and high["days_of_cover"] > low["days_of_cover"]


def test_matched_stock_interpolates_on_baseline_curve():
    s = pd.DataFrame({"model": ["base", "base", "m"], "level": [0.8, 0.9, 0.9], "cat_id": "FOODS",
                      "fill_rate": [0.90, 0.96, 0.93], "days_of_cover": [1.0, 2.0, 1.2]})
    m = matched_stock(s, "m", "base").iloc[0]
    assert np.isclose(m["base_days_of_cover"], 1.5) and np.isclose(m["stock_saving_pct"], 20.0)
