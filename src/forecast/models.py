"""Forecast models: two baselines and LightGBM.

Baselines set the bar a model must clear to be worth its complexity:
- seasonal naive: each day repeats the same weekday of the last observed week
- moving average: every day gets the mean of the last 28 days

LightGBM is one model per training group (see config `model.scope`) across all
items, with a Tweedie objective. Tweedie fits non-negative targets with a spike
at zero and a long right tail, which is what intermittent unit sales look like.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd


def seasonal_naive(train: np.ndarray, horizon: int, season: int = 7) -> np.ndarray:
    """Repeat the last `season` days. train: (n_series, T) up to the cutoff."""
    last = np.asarray(train[:, -season:], dtype=np.float64)
    reps = int(np.ceil(horizon / season))
    return np.tile(last, reps)[:, :horizon]


def moving_average(train: np.ndarray, horizon: int, window: int = 28) -> np.ndarray:
    mean = np.asarray(train[:, -window:], dtype=np.float64).mean(axis=1, keepdims=True)
    return np.repeat(mean, horizon, axis=1)


@dataclass
class FitResult:
    booster: lgb.Booster
    best_iteration: int
    valid_score: float


def fit_lgb(
    train_df: pd.DataFrame,
    features: list[str],
    params: dict,
    num_boost_round: int,
    early_stopping_rounds: int,
    valid_days: int,
    refit: bool,
    target: str = "sales",
) -> FitResult:
    """Early-stop on the last `valid_days` of the training window, then (optionally) refit on all of it.

    The validation days are inside the training window, before the cutoff, so the
    test window is never used to choose the number of trees.
    """
    last = int(train_df["d"].max())
    is_val = train_df["d"].to_numpy() > last - valid_days
    fit_part, val_part = train_df.loc[~is_val], train_df.loc[is_val]

    dtrain = lgb.Dataset(fit_part[features], fit_part[target], free_raw_data=True)
    dvalid = lgb.Dataset(val_part[features], val_part[target], reference=dtrain, free_raw_data=True)
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dvalid],
        valid_names=["valid"],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )
    best = booster.best_iteration or num_boost_round
    score = float(booster.best_score["valid"][params.get("metric", "rmse")])
    if refit:
        dall = lgb.Dataset(train_df[features], train_df[target], free_raw_data=True)
        booster = lgb.train(params, dall, num_boost_round=best)
    return FitResult(booster=booster, best_iteration=best, valid_score=score)
