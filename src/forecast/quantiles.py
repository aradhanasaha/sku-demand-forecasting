"""Milestone 4: quantile forecasts, so a planner can choose a service level.

A P90 forecast is a number that daily sales should stay at or below on 90% of days.
One LightGBM model is trained per store, fold and quantile, on the same rows and
features as the Milestone 3 point model (flagged stockout days dropped).

- Crossing: the four models are independent, so P95 can land below P90. The four
  values are sorted per item-day, which never makes total pinball loss worse. The
  share of item-days that needed it is reported.
- Baseline quantiles: point baseline plus quantiles of that baseline's own errors,
  measured per series on the 28-day blocks just before the cutoff.
- Calibration on counts: sales are whole units and often zero. If an item sells nothing
  on 70% of days, no forecast can have exactly 50% of days at or below it. So two shares
  are reported, strictly below and at or below. A well-calibrated quantile for count data
  has alpha between the two.

Settings are fixed in config before any fold runs; nothing is tuned on a test window.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from collections.abc import Callable
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from forecast.backtest import prepare_store_fold, run_fingerprint
from forecast.config import Config
from forecast.data import ID_COLS, list_stores, load_long_store, load_sales, output_path
from forecast.features import feature_names
from forecast.metrics import calibration, pinball
from forecast.models import moving_average, seasonal_naive

MODELS = ["snaive", "ma28", "lgb"]


def col(model: str, alpha: float) -> str:
    return f"{model}_p{round(alpha * 100)}"


def fix_crossing(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort quantiles (last axis, ascending alpha). Also returns which rows were out of order."""
    crossed = (np.diff(q, axis=-1) < 0).any(axis=-1)
    return np.sort(q, axis=-1), crossed


def baseline_quantiles(
    train: np.ndarray,
    horizon: int,
    alphas: list[float],
    origins: int,
    point: Callable[[np.ndarray, int], np.ndarray],
) -> np.ndarray:
    """(n_series, horizon, n_alphas): point forecast plus the series' own past error quantiles.

    `train` ends at the cutoff. The baseline is replayed at `origins` earlier cutoffs, each one
    horizon apart, so every error used was already known on the cutoff day.
    """
    t = train.shape[1]
    errors = []
    for k in range(1, origins + 1):
        c = t - k * horizon
        errors.append(train[:, c : c + horizon] - point(train[:, :c], horizon))
    err_q = np.quantile(np.concatenate(errors, axis=1), alphas, axis=1).T  # (n_series, n_alphas)
    return np.clip(point(train, horizon)[:, :, None] + err_q[:, None, :], 0, None)


def quantile_params(cfg: Config, alpha: float) -> dict:
    """Milestone 3 tree settings with the Tweedie loss swapped for the quantile loss."""
    p = {k: v for k, v in cfg.model.lgb_params.items() if k != "tweedie_variance_power"}
    p.update({"objective": "quantile", "metric": "quantile", "alpha": alpha,
              "seed": cfg.seed, "deterministic": True, "force_row_wise": True})
    return p


def fit_quantiles(
    train_df: pd.DataFrame, features: list[str], cfg: Config, alphas: list[float], label: str = ""
) -> tuple[list[lgb.Booster], list[dict]]:
    """One booster per alpha. Same early stopping and refit as the point model.

    Binning does not depend on alpha, so the binned datasets are built once and shared.
    """
    m = cfg.model
    is_val = train_df["d"].to_numpy() > int(train_df["d"].max()) - m.valid_days
    fit_part, val_part = train_df.loc[~is_val], train_df.loc[is_val]
    base = quantile_params(cfg, alphas[0])
    dtrain = lgb.Dataset(fit_part[features], fit_part["sales"], params=base).construct()
    dvalid = lgb.Dataset(val_part[features], val_part["sales"], reference=dtrain, params=base).construct()
    del fit_part, val_part
    dall = lgb.Dataset(train_df[features], train_df["sales"], params=base).construct() if m.refit else None

    boosters, log = [], []
    for a in alphas:
        t0 = time.time()
        p = quantile_params(cfg, a)
        b = lgb.train(p, dtrain, num_boost_round=m.num_boost_round, valid_sets=[dvalid], valid_names=["valid"],
                      callbacks=[lgb.early_stopping(m.early_stopping_rounds, verbose=False)])
        best = b.best_iteration or m.num_boost_round
        score = float(b.best_score["valid"]["quantile"])
        if dall is not None:
            b = lgb.train(p, dall, num_boost_round=best)
        boosters.append(b)
        log.append({"group": label, "alpha": a, "train_rows": len(train_df), "best_iteration": best,
                    "valid_pinball": score, "seconds": round(time.time() - t0, 1)})
        print(f"    {label} P{round(a * 100)}: {best} trees, {log[-1]['seconds']:.0f}s", flush=True)
    return boosters, log


def run_store_fold(cfg: Config, src: Path, store: str, cutoff: int, alphas: list[float]) -> dict:
    """Train and predict one store. `oos` is the full-history stockout flag, used only for scoring."""
    long = load_long_store(src, store)
    h = cfg.backtest.horizon
    in_test = (long["d"] > cutoff) & (long["d"] <= cutoff + h)
    oos = long.loc[in_test, ["id", "d", "oos_flag"]].copy()
    fe = prepare_store_fold(long, cutoff, cfg)
    del long
    feats = feature_names(cfg.features)
    d = fe["d"].to_numpy()
    rows = (d > cutoff - cfg.model.train_window_days) & (d <= cutoff) & (fe["oos_flag"].to_numpy() == 0)
    future = fe.loc[d > cutoff]
    train = fe.loc[rows]
    del fe
    boosters, log = fit_quantiles(train, feats, cfg, alphas, store)
    q = np.column_stack([b.predict(future[feats]) for b in boosters]).clip(0, None)
    return {"id": future["id"].astype(str).to_numpy(), "d": future["d"].to_numpy().astype(int), "q": q,
            "oos_id": oos["id"].astype(str).to_numpy(), "oos_d": oos["d"].to_numpy().astype(int),
            "oos": oos["oos_flag"].to_numpy(), "log": log}


def quantile_fingerprint(cfg: Config, src: Path) -> str:
    """Milestone 3 fingerprint plus the quantile list and this file."""
    h = hashlib.sha256(run_fingerprint(cfg, src).encode())
    h.update(json.dumps(cfg.quantiles).encode())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()[:16]


def score(preds: pd.DataFrame, alphas: list[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pinball loss and calibration per fold, model and alpha: overall, by category, by demand class.

    `days` = all, or no_stockout (likely stockout days in the test window left out of scoring).
    """
    pin, cal = [], []
    for days, sub in {"all": preds, "no_stockout": preds[preds["oos"] == 0]}.items():
        cuts = [("overall", "ALL", sub)]
        for by in ("cat_id", "demand_class"):
            if by in sub:
                cuts += [(by, str(g), x) for g, x in sub.groupby(by, observed=True)]
        for by, group, x in cuts:
            for fold, f in x.groupby("fold"):
                y = f["actual"].to_numpy()
                for mdl in MODELS:
                    for a in alphas:
                        q = f[col(mdl, a)].to_numpy()
                        key = {"days": days, "by": by, "group": group, "fold": fold, "model": mdl, "alpha": a}
                        below, at_or_below = calibration(y, q)
                        pin.append({**key, "n": len(y), "pinball": pinball(y, q, a)})
                        cal.append({**key, "n": len(y), "below": below, "at_or_below": at_or_below})
    return pd.DataFrame(pin), pd.DataFrame(cal)


def run_quantiles(cfg: Config, sample: bool = False) -> dict:
    src = output_path(cfg, sample)
    if not src.exists():
        raise FileNotFoundError(f"{src} not found. Run `python -m forecast data` first.")
    out_dir = cfg.paths.outputs_dir / ("quantiles_sample" if sample else "quantiles")
    ckpt_dir = out_dir / "checkpoints" / quantile_fingerprint(cfg, src)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    alphas, h = sorted(cfg.quantiles), cfg.backtest.horizon

    wide = load_sales(cfg, sample=sample)
    hier = wide[ID_COLS].astype(str).reset_index(drop=True)
    mat = wide[[c for c in wide.columns if c.startswith("d_")]].to_numpy(dtype=np.float32)
    del wide
    id_index = {k: i for i, k in enumerate(hier["id"])}
    n = len(hier)
    eda_stats = cfg.paths.outputs_dir / ("eda_sample" if sample else "eda") / "series_stats.parquet"
    demand_class = (pd.read_parquet(eda_stats, columns=["id", "demand_class"]).astype(str)
                    .set_index("id")["demand_class"] if eda_stats.exists() else None)

    frames, all_log, crossing = [], [], {}
    for k, cutoff in enumerate(cfg.backtest.cutoffs, start=1):
        print(f"Fold {k}: train <= d_{cutoff}, forecast d_{cutoff + 1}..d_{cutoff + h}", flush=True)
        q_lgb = np.full((n, h, len(alphas)), np.nan)
        oos = np.zeros((n, h), dtype=np.int8)
        for store in list_stores(src):
            ckpt = ckpt_dir / f"fold{k}_{store}.pkl"
            if ckpt.exists():
                with open(ckpt, "rb") as f:
                    res = pickle.load(f)
                print(f"    {store}: loaded from checkpoint", flush=True)
            else:
                res = run_store_fold(cfg, src, store, cutoff, alphas)
                tmp = ckpt.with_suffix(".tmp")
                with open(tmp, "wb") as f:
                    pickle.dump(res, f)
                tmp.replace(ckpt)  # atomic: a half-written checkpoint is never picked up
            q_lgb[[id_index[i] for i in res["id"]], res["d"] - cutoff - 1] = res["q"]
            oos[[id_index[i] for i in res["oos_id"]], res["oos_d"] - cutoff - 1] = res["oos"]
            all_log += [{"fold": k, **r} for r in res["log"]]
        if np.isnan(q_lgb).any():
            raise RuntimeError(f"fold {k}: some item-days have no quantile forecast")
        q_lgb, crossed = fix_crossing(q_lgb)
        crossing[f"fold{k}"] = float(crossed.mean())

        hist = mat[:, :cutoff]
        origins = cfg.baseline_error_origins
        qs = {"snaive": baseline_quantiles(hist, h, alphas, origins, seasonal_naive),
              "ma28": baseline_quantiles(hist, h, alphas, origins, moving_average), "lgb": q_lgb}
        out = pd.DataFrame({"id": np.repeat(hier["id"].to_numpy(), h),
                            "d": np.tile(np.arange(cutoff + 1, cutoff + h + 1), n),
                            "actual": mat[:, cutoff : cutoff + h].reshape(-1), "oos": oos.reshape(-1)})
        for mdl in MODELS:
            for j, a in enumerate(alphas):
                out[col(mdl, a)] = qs[mdl][:, :, j].reshape(-1).astype(np.float32)
        out.to_parquet(out_dir / f"preds_fold{k}.parquet", index=False)
        out["fold"] = k
        out["cat_id"] = np.repeat(hier["cat_id"].to_numpy(), h)
        if demand_class is not None:
            out["demand_class"] = out["id"].map(demand_class)
        frames.append(out)

    pin, cal = score(pd.concat(frames, ignore_index=True), alphas)
    pin.to_csv(out_dir / "pinball.csv", index=False)
    cal.to_csv(out_dir / "calibration.csv", index=False)
    pd.DataFrame(all_log).to_csv(out_dir / "train_log.csv", index=False)

    p = pin.query("days == 'all' and by == 'overall'").groupby(["model", "alpha"])["pinball"].mean()
    c = cal.query("days == 'all' and by == 'overall' and model == 'lgb'").groupby("alpha")[["below", "at_or_below"]].mean()
    results = {
        "crossing_share": crossing,
        "mean_pinball": {m: {str(a): float(p[m, a]) for a in alphas} for m in MODELS},
        "calibration_lgb": {str(a): {"below": float(c.loc[a, "below"]), "at_or_below": float(c.loc[a, "at_or_below"]),
                                     "within_3_points": bool(abs(c.loc[a, "at_or_below"] - a) <= 0.03)}
                            for a in alphas},
        "lgb_beats_both_every_alpha": bool(all(p["lgb", a] < min(p["snaive", a], p["ma28", a]) for a in alphas)),
    }
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    return results
