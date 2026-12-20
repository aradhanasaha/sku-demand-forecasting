"""Milestone 3: rolling-origin backtest of baselines vs LightGBM.

For each cutoff (config backtest.cutoffs):
    1. History = days <= cutoff. Forecast window = the next `horizon` days.
    2. Stockout flags are recomputed on history only (the stored flag uses the
       full history and could peek past the cutoff when a zero run crosses it).
    3. Features are built with all post-cutoff sales zeroed (see features.py).
    4. Baselines use the raw sales matrix up to the cutoff.
    5. LightGBM trains on the last `train_window_days` before the cutoff, with
       flagged stockout days dropped from the target (their true demand is unknown).
       Optionally a second model keeps them as zeros, to measure the bias.
    6. Everything is scored with WRMSSE against the actual sales.

Model settings are fixed in config before any fold runs; nothing is tuned on a test window.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from forecast.config import Config
from forecast.data import ID_COLS, flag_stockouts, list_stores, load_long_store, load_sales, output_path
from forecast.features import build_features, feature_names
from forecast.metrics import Evaluation, evaluate, weighted_rmsse_by
from forecast.models import fit_lgb, moving_average, seasonal_naive


def history_pad(cfg: Config) -> int:
    """Days of history needed before the first training row so every lag and rolling window is filled."""
    f = cfg.features
    return max(max(f.lags), f.rolling_shift + max(f.rolling_windows) - 1)


def prepare_store_fold(long: pd.DataFrame, cutoff: int, cfg: Config) -> pd.DataFrame:
    """Recompute stockout flags on history only, trim to the rows this fold needs, build features."""
    h = cfg.backtest.horizon
    hist = long.loc[long["d"] <= cutoff]
    flagged = flag_stockouts(hist, cfg.stockout)["oos_flag"].to_numpy()
    long = long.loc[long["d"] <= cutoff + h].copy()
    # Same row filter, same order as `hist`, so the recomputed flags line up row for row.
    long["oos_flag"] = np.int8(0)
    long.loc[long["d"] <= cutoff, "oos_flag"] = flagged
    first_day = cutoff - cfg.model.train_window_days + 1 - history_pad(cfg)
    long = long.loc[long["d"] >= first_day].reset_index(drop=True)
    return build_features(long, cutoff, h, cfg.features)


def run_fingerprint(cfg: Config, src: Path) -> str:
    """Hash of everything that affects a store's forecasts: settings, input data and code.

    Checkpoints live under this hash, so changing any of them can never reuse stale results.
    """
    settings = {k: v for k, v in asdict(cfg).items()
                if k in ("seed", "backtest", "stockout", "features", "model")}
    h = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for f in sorted(src.rglob("*.parquet")):
        st = f.stat()
        h.update(f"{f.relative_to(src)}:{st.st_size}:{st.st_mtime_ns}".encode())
    for name in ("data.py", "features.py", "models.py", "backtest.py"):
        h.update((Path(__file__).parent / name).read_bytes())
    return h.hexdigest()[:16]


def _params(cfg: Config) -> dict:
    p = dict(cfg.model.lgb_params)
    p.update({"seed": cfg.seed, "deterministic": True, "force_row_wise": True})
    return p


def run_fold(
    cfg: Config,
    fold: int,
    cutoff: int,
    src: Path,
    hier: pd.DataFrame,
    mat: np.ndarray,
    id_index: dict[str, int],
    ckpt_dir: Path,
) -> tuple[Evaluation, dict[str, np.ndarray], pd.DataFrame, list[dict]]:
    h, m = cfg.backtest.horizon, cfg.model
    train_mat, actual = mat[:, :cutoff], mat[:, cutoff : cutoff + h]
    preds: dict[str, np.ndarray] = {
        "snaive": seasonal_naive(train_mat, h),
        "ma28": moving_average(train_mat, h),
    }
    variants = {"lgb": True} | ({"lgb_keep_oos": False} if m.compare_keep_oos else {})
    for v in variants:
        preds[v] = np.zeros_like(actual, dtype=np.float64)
    dollars = np.zeros(len(hier))
    feats = feature_names(cfg.features)
    params = _params(cfg)
    importance, log = [], []

    def place(frame: pd.DataFrame, values: np.ndarray, key: str) -> None:
        rows = frame["id"].astype(str).map(id_index).to_numpy()
        cols = frame["d"].to_numpy().astype(int) - cutoff - 1
        preds[key][rows, cols] = np.clip(values, 0, None)

    def train_and_predict(frames: list[pd.DataFrame], label: str) -> None:
        fe = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        if len(frames) > 1:  # stores carry different category sets, so concat falls back to strings
            for c in ["item_id", "dept_id", "cat_id", "store_id", "state_id", "event_type_1", "event_name_1"]:
                fe[c] = fe[c].astype("category")
        d = fe["d"].to_numpy()
        in_window = (d > cutoff - m.train_window_days) & (d <= cutoff)
        future = fe.loc[d > cutoff]
        for v, drop_oos in variants.items():
            rows = in_window & ((fe["oos_flag"].to_numpy() == 0) if drop_oos else True)
            t0 = time.time()
            res = fit_lgb(fe.loc[rows], feats, params, m.num_boost_round, m.early_stopping_rounds,
                          m.valid_days, m.refit)
            place(future, res.booster.predict(future[feats]), v)
            secs = time.time() - t0
            log.append({"fold": fold, "group": label, "model": v, "train_rows": int(rows.sum()),
                        "best_iteration": res.best_iteration, "valid_rmse": res.valid_score,
                        "seconds": round(secs, 1)})
            print(f"    {label} {v}: {int(rows.sum()):,} rows, {res.best_iteration} trees, {secs:.0f}s")
            if v == "lgb":
                gain = res.booster.feature_importance("gain")
                importance.append(pd.DataFrame({"fold": fold, "group": label, "feature": feats, "gain": gain}))

    pending: list[pd.DataFrame] = []
    for store in list_stores(src):
        ckpt = ckpt_dir / f"fold{fold}_{store}.pkl"
        store_rows = np.flatnonzero((hier["store_id"] == store).to_numpy())
        if m.scope == "store" and ckpt.exists():
            with open(ckpt, "rb") as f:
                saved = pickle.load(f)
            for v in variants:
                preds[v][store_rows] = saved["preds"][v]
            dollars[store_rows] = saved["dollars"]
            log += saved["log"]
            importance += saved["importance"]
            print(f"    {store}: loaded from checkpoint", flush=True)
            continue
        n_log, n_imp = len(log), len(importance)
        long = load_long_store(src, store)
        w = long.loc[(long["d"] > cutoff - 28) & (long["d"] <= cutoff)]
        usd = (w["sales"] * w["sell_price"].fillna(0)).groupby(w["id"].astype(str)).sum()
        dollars[usd.index.map(id_index).to_numpy()] = usd.to_numpy()
        fe = prepare_store_fold(long, cutoff, cfg)
        del long
        if m.scope == "store":
            train_and_predict([fe], store)
            tmp = ckpt.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                pickle.dump({"preds": {v: preds[v][store_rows] for v in variants},
                             "dollars": dollars[store_rows], "log": log[n_log:],
                             "importance": importance[n_imp:]}, f)
            tmp.replace(ckpt)  # atomic: a half-written checkpoint is never picked up
        else:
            pending.append(fe)
    if pending:
        train_and_predict(pending, "global")

    ev = evaluate(hier, train_mat, actual, dollars, preds)
    imp = pd.concat(importance, ignore_index=True) if importance else pd.DataFrame()
    return ev, preds, imp, log


def run_backtest(cfg: Config, sample: bool = False) -> dict:
    src = output_path(cfg, sample)
    if not src.exists():
        raise FileNotFoundError(f"{src} not found. Run `python -m forecast data` first.")
    out_dir = cfg.paths.outputs_dir / ("backtest_sample" if sample else "backtest")
    out_dir.mkdir(parents=True, exist_ok=True)

    wide = load_sales(cfg, sample=sample)
    d_cols = [c for c in wide.columns if c.startswith("d_")]
    hier = wide[ID_COLS].astype(str).reset_index(drop=True)
    mat = wide[d_cols].to_numpy(dtype=np.float32)
    id_index = {k: i for i, k in enumerate(hier["id"])}
    del wide

    eda_stats = cfg.paths.outputs_dir / ("eda_sample" if sample else "eda") / "series_stats.parquet"
    demand_class = (
        pd.read_parquet(eda_stats, columns=["id", "demand_class"]).set_index("id")["demand_class"].astype(str)
        if eda_stats.exists() else None
    )

    ckpt_dir = out_dir / "checkpoints" / run_fingerprint(cfg, src)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    results: dict = {"folds": [], "scope": cfg.model.scope}
    all_imp, all_log, by_level, breakdown = [], [], [], []
    for k, cutoff in enumerate(cfg.backtest.cutoffs, start=1):
        print(f"Fold {k}: train <= d_{cutoff}, forecast d_{cutoff + 1}..d_{cutoff + cfg.backtest.horizon}")
        ev, preds, imp, log = run_fold(cfg, k, cutoff, src, hier, mat, id_index, ckpt_dir)
        models = list(preds)
        actual = mat[:, cutoff : cutoff + cfg.backtest.horizon]

        # Bias: total forecast units vs actual units, per category (censoring shows up here).
        bias = {
            mdl: {
                cat: float(preds[mdl][(hier["cat_id"] == cat).to_numpy()].sum()
                           / actual[(hier["cat_id"] == cat).to_numpy()].sum() - 1)
                for cat in sorted(hier["cat_id"].unique())
            }
            for mdl in models
        }
        fold_res = {"fold": k, "cutoff": cutoff, "wrmsse": ev.wrmsse, "bias_by_cat": bias}
        results["folds"].append(fold_res)
        print("  WRMSSE:", {m_: round(v, 4) for m_, v in ev.wrmsse.items()})

        by_level.append(ev.by_level.assign(fold=k))
        s = ev.series.copy()
        s["id"] = s["item_id"] + "_" + s["store_id"] + "_evaluation"
        s = s.merge(hier[["id", "cat_id"]], on="id", how="left")
        keys = {"cat_id": s["cat_id"], "store_id": s["store_id"]}
        if demand_class is not None:
            keys["demand_class"] = s["id"].map(demand_class)
        for name, key in keys.items():
            t = weighted_rmsse_by(s, key, models).reset_index(names="group")
            breakdown.append(t.assign(fold=k, by=name))
        cat_lvl = ev.groups["cat"].assign(fold=k)
        breakdown.append(
            cat_lvl.rename(columns={"cat_id": "group", **{f"rmsse_{m_}": m_ for m_ in models}})
            [["group", *models]].assign(fold=k, by="cat_aggregate")
        )
        all_imp.append(imp)
        all_log += log

        n, hzn = mat.shape[0], cfg.backtest.horizon
        pl = pd.DataFrame({"id": np.repeat(hier["id"].to_numpy(), hzn),
                           "d": np.tile(np.arange(cutoff + 1, cutoff + hzn + 1), n),
                           "actual": actual.reshape(-1)})
        for m_ in models:
            pl[m_] = preds[m_].reshape(-1).astype(np.float32)
        pl.to_parquet(out_dir / f"preds_fold{k}.parquet", index=False)

    w = pd.DataFrame([{**f["wrmsse"], "fold": f["fold"]} for f in results["folds"]]).set_index("fold")
    mean = w.mean()
    results["mean_wrmsse"] = mean.to_dict()
    results["lgb_vs_snaive_pct"] = {
        **{f"fold{i}": float(100 * (1 - w.loc[i, "lgb"] / w.loc[i, "snaive"])) for i in w.index},
        "mean": float(100 * (1 - mean["lgb"] / mean["snaive"])),
    }
    results["lgb_beats_both_every_fold"] = bool(((w["lgb"] < w["snaive"]) & (w["lgb"] < w["ma28"])).all())

    pd.concat(by_level).to_csv(out_dir / "wrmsse_by_level.csv", index=False)
    pd.concat(breakdown).to_csv(out_dir / "rmsse_breakdown.csv", index=False)
    pd.concat(all_imp).to_csv(out_dir / "feature_importance.csv", index=False)
    pd.DataFrame(all_log).to_csv(out_dir / "train_log.csv", index=False)
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: results[k] for k in ["mean_wrmsse", "lgb_vs_snaive_pct", "lgb_beats_both_every_fold"]},
                     indent=2))
    return results
