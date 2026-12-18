"""Milestone 2: decision-focused EDA. Computes summary tables; the notebook only draws them.

Questions answered:
    1. How intermittent is demand?     -> series-level ADI / CV2 classes
    2. What drives it?                 -> weekday/month seasonality, event and SNAP lift, price elasticity
    3. How big is the stockout problem? -> share of series and days flagged, run lengths, hidden units

The long table is read one store at a time (about 4.7M rows each) to keep memory low.
All outputs go to outputs/eda/ as Parquet plus a JSON of headline numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from forecast.config import Config, Eda
from forecast.data import output_path

CLASSES = ["smooth", "erratic", "intermittent", "lumpy"]


# --------------------------------------------------------------------------- #
# 1. Intermittency
# --------------------------------------------------------------------------- #
def series_demand_stats(long: pd.DataFrame) -> pd.DataFrame:
    """Per-series demand statistics, computed on days NOT flagged as stockouts.

    Stockout days are censored (true demand unknown), so counting them as zeros
    would make series look more intermittent than they are.
    """
    keys = ["id", "item_id", "dept_id", "cat_id", "store_id"]
    obs = long.loc[long["oos_flag"] == 0, keys + ["sales"]].copy()
    s = obs["sales"].astype(np.float64)
    obs["nz"] = (s > 0).astype(np.int32)
    obs["s"] = s
    obs["s2"] = s * s
    g = obs.groupby(keys, observed=True).agg(
        n_days=("sales", "size"), n_nonzero=("nz", "sum"), units=("s", "sum"), units_sq=("s2", "sum")
    )
    total = long.groupby(keys, observed=True).agg(
        days_total=("sales", "size"), oos_days=("oos_flag", "sum")
    )
    g = total.join(g, how="left").fillna({"n_days": 0, "n_nonzero": 0, "units": 0.0, "units_sq": 0.0})
    g = g.reset_index()
    g["zero_share"] = 1.0 - g["n_nonzero"] / g["n_days"].where(g["n_days"] > 0)
    g["mean_daily"] = g["units"] / g["n_days"].where(g["n_days"] > 0)
    nz = g["n_nonzero"].where(g["n_nonzero"] > 0)
    mean_nz = g["units"] / nz
    var_nz = (g["units_sq"] / nz - mean_nz**2).clip(lower=0)
    g["adi"] = g["n_days"] / nz
    g["cv2"] = var_nz / mean_nz**2
    g["oos_share"] = g["oos_days"] / g["days_total"]
    # Units probably lost to stockouts: flagged days x the series' normal daily rate.
    g["hidden_units_est"] = g["oos_days"] * g["mean_daily"].fillna(0)
    return g.drop(columns=["units_sq"])


def classify_demand(adi: pd.Series, cv2: pd.Series, rule: Eda) -> pd.Series:
    """Syntetos-Boylan classes. ADI splits regular vs intermittent timing; CV2 splits stable vs volatile size."""
    frequent = adi < rule.adi_threshold
    stable = cv2 < rule.cv2_threshold
    out = np.select(
        [frequent & stable, frequent & ~stable, ~frequent & stable, ~frequent & ~stable],
        CLASSES,
        default="unknown",
    )
    out = np.where(adi.isna(), "unknown", out)
    return pd.Series(pd.Categorical(out, categories=CLASSES + ["unknown"]), index=adi.index)


# --------------------------------------------------------------------------- #
# 2. Drivers: daily aggregates, seasonality, events, SNAP
# --------------------------------------------------------------------------- #
def daily_by_state_cat(long: pd.DataFrame) -> pd.DataFrame:
    """Daily totals per state and category, with calendar fields attached."""
    g = long.groupby(["d", "state_id", "cat_id"], observed=True).agg(
        sales=("sales", "sum"),
        n_active=("sales", "size"),
        n_oos=("oos_flag", "sum"),
        date=("date", "first"),
        wday=("wday", "first"),
        month=("month", "first"),
        year=("year", "first"),
        event_name_1=("event_name_1", "first"),
        event_type_1=("event_type_1", "first"),
        snap=("snap", "first"),
    )
    return g.reset_index()


def seasonality_index(daily: pd.DataFrame, by: str) -> pd.DataFrame:
    """Average sales per active series by `by` (wday or month), divided by the overall average (1.0 = typical)."""
    d = daily.groupby(["d", "cat_id", by], observed=True)[["sales", "n_active"]].sum().reset_index()
    d["sps"] = d["sales"] / d["n_active"]
    idx = d.groupby(["cat_id", by], observed=True)["sps"].mean().rename("index").reset_index()
    idx["index"] /= idx.groupby("cat_id", observed=True)["index"].transform("mean")
    return idx


def event_lift(daily: pd.DataFrame, window_weeks: int) -> pd.DataFrame:
    """Sales on each event day vs the same weekday in the surrounding weeks (non-event days only).

    Comparing to the same weekday removes the weekly pattern; using nearby weeks
    removes trend and season. Lift = event-day sales per series / baseline - 1.
    """
    d = daily.groupby(["d", "cat_id"], observed=True).agg(
        sales=("sales", "sum"),
        n_active=("n_active", "sum"),
        date=("date", "first"),
        event_name_1=("event_name_1", "first"),
        event_type_1=("event_type_1", "first"),
    ).reset_index()
    d["sps"] = d["sales"] / d["n_active"]
    d["is_event"] = d["event_name_1"].notna()
    rows = []
    for cat, g in d.groupby("cat_id", observed=True):
        g = g.set_index("d").sort_index()
        normal = g.loc[~g["is_event"], "sps"]
        for day, r in g.loc[g["is_event"]].iterrows():
            near = [day + 7 * k for k in range(-window_weeks, window_weeks + 1) if k != 0]
            base = normal.reindex(near).dropna()
            if len(base) < 2:
                continue
            rows.append(
                {
                    "cat_id": cat,
                    "date": r["date"],
                    "event_name": r["event_name_1"],
                    "event_type": r["event_type_1"],
                    "lift": r["sps"] / base.mean() - 1.0,
                }
            )
    return pd.DataFrame(rows)


def snap_lift(daily: pd.DataFrame) -> pd.DataFrame:
    """SNAP-day vs non-SNAP-day sales per series, within the same state, category and calendar month.

    Comparing within a month removes season and trend. SNAP days fall early in the
    month in all three states, so some of this lift can be early-month (payday) effect.
    """
    d = daily.copy()
    d["sps"] = d["sales"] / d["n_active"]
    m = d.groupby(["state_id", "cat_id", "year", "month", "snap"], observed=True)["sps"].mean().unstack("snap")
    m = m.dropna()
    m["lift"] = m[1] / m[0] - 1.0
    out = m["lift"].groupby(["state_id", "cat_id"], observed=True).agg(["median", "mean", "count"]).reset_index()
    return out.rename(columns={"median": "lift_median", "mean": "lift_mean", "count": "n_months"})


# --------------------------------------------------------------------------- #
# 2b. Price elasticity
# --------------------------------------------------------------------------- #
def weekly_series(long: pd.DataFrame) -> pd.DataFrame:
    """Weekly units and price per series. Only full weeks with no stockout days and at least one sale are kept."""
    g = long.groupby(["id", "wm_yr_wk"], observed=True).agg(
        units=("sales", "sum"),
        price=("sell_price", "first"),
        n_days=("sales", "size"),
        n_oos=("oos_flag", "sum"),
        dept_id=("dept_id", "first"),
        store_id=("store_id", "first"),
    ).reset_index()
    keep = (g["n_days"] == 7) & (g["n_oos"] == 0) & (g["units"] > 0) & (g["price"] > 0)
    return g.loc[keep, ["id", "wm_yr_wk", "dept_id", "store_id", "units", "price"]].reset_index(drop=True)


def _two_way_demean(df: pd.DataFrame, cols: list[str], g1: str, g2: list[str], iters: int) -> pd.DataFrame:
    """Remove series means and store x dept x week means by alternating projections (two-way fixed effects)."""
    out = df[cols].astype(np.float64).copy()
    k1 = df[g1]
    k2 = [df[c] for c in g2]
    for _ in range(iters):
        out -= out.groupby(k1, observed=True).transform("mean")
        out -= out.groupby(k2, observed=True).transform("mean")
    return out


def price_elasticity(weekly: pd.DataFrame, iters: int) -> pd.DataFrame:
    """Log-log price elasticity per department.

    log(units) = beta * log(price) + series effect + store-dept-week effect.
    Series effects absorb that some items always sell more; week effects absorb
    seasons, holidays and store-wide shocks. Beta is then driven by price changes
    of the same item in the same store, relative to its peers that week.
    Standard errors are clustered by series.
    """
    w = weekly.copy()
    w["ly"] = np.log(w["units"].astype(np.float64))
    w["lp"] = np.log(w["price"].astype(np.float64))
    rows = []
    for dept, g in w.groupby("dept_id", observed=True):
        dm = _two_way_demean(g, ["ly", "lp"], "id", ["store_id", "wm_yr_wk"], iters)
        varies = dm["lp"].abs() > 1e-9
        if varies.sum() < 100:
            continue
        y, x = dm.loc[varies, "ly"], dm.loc[varies, "lp"]
        groups = g.loc[varies, "id"].cat.codes.to_numpy()
        fit = sm.OLS(y.to_numpy(), x.to_numpy()[:, None]).fit(cov_type="cluster", cov_kwds={"groups": groups})
        rows.append(
            {
                "dept_id": dept,
                "elasticity": float(fit.params[0]),
                "se": float(fit.bse[0]),
                "n_weeks": int(varies.sum()),
                "n_series": int(g.loc[varies, "id"].nunique()),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 3. Stockout runs
# --------------------------------------------------------------------------- #
def oos_run_lengths(long: pd.DataFrame) -> pd.DataFrame:
    """Length of each flagged stockout run (input ordered by series then day)."""
    flag = long["oos_flag"].to_numpy().astype(bool)
    codes = long["id"].cat.codes.to_numpy()
    if not flag.any():
        return pd.DataFrame({"id": pd.Series(dtype="object"), "cat_id": pd.Series(dtype="object"),
                             "run_days": pd.Series(dtype="int64")})
    start = flag.copy()
    start[1:] &= ~flag[:-1] | (codes[1:] != codes[:-1])
    run_id = np.cumsum(start) - 1
    lengths = np.bincount(run_id[flag])
    first = np.flatnonzero(start)
    return pd.DataFrame({
        "id": long["id"].astype(str).to_numpy()[first],
        "cat_id": long["cat_id"].astype(str).to_numpy()[first],
        "run_days": lengths,
    })


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
LONG_COLS = [
    "id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "d", "date", "wday", "month", "year",
    "wm_yr_wk", "event_name_1", "event_type_1", "snap", "sell_price", "sales", "oos_flag",
]


def _stores(path: Path) -> list[str]:
    return sorted(p.name.split("=", 1)[1] for p in path.glob("store_id=*"))


def _load_store(path: Path, store: str) -> pd.DataFrame:
    df = pd.read_parquet(path / f"store_id={store}")
    df["store_id"] = pd.Categorical([store] * len(df))
    for c in ["id", "item_id", "dept_id", "cat_id", "state_id"]:
        df[c] = df[c].astype("category")
    return df.sort_values(["id", "d"], kind="stable").reset_index(drop=True)[LONG_COLS]


def run_eda(cfg: Config, sample: bool = False) -> dict:
    src = output_path(cfg, sample)
    if not src.exists():
        raise FileNotFoundError(f"{src} not found. Run `python -m forecast data` first.")
    out_dir = cfg.paths.outputs_dir / ("eda_sample" if sample else "eda")
    out_dir.mkdir(parents=True, exist_ok=True)

    series, daily, weekly, runs = [], [], [], []
    for store in _stores(src):
        long = _load_store(src, store)
        series.append(series_demand_stats(long))
        daily.append(daily_by_state_cat(long))
        weekly.append(weekly_series(long))
        runs.append(oos_run_lengths(long))
        print(f"  {store}: {len(long):,} rows")
        del long

    s = pd.concat(series, ignore_index=True)
    s["demand_class"] = classify_demand(s["adi"], s["cv2"], cfg.eda)
    for c in ["id", "item_id", "dept_id", "cat_id", "store_id"]:
        s[c] = s[c].astype(str)

    dl = pd.concat([d.assign(state_id=d["state_id"].astype(str), cat_id=d["cat_id"].astype(str)) for d in daily])
    dl = dl.groupby(["d", "state_id", "cat_id"], as_index=False).agg(
        sales=("sales", "sum"), n_active=("n_active", "sum"), n_oos=("n_oos", "sum"),
        date=("date", "first"), wday=("wday", "first"), month=("month", "first"), year=("year", "first"),
        event_name_1=("event_name_1", "first"), event_type_1=("event_type_1", "first"), snap=("snap", "first"),
    )
    for c in ["event_name_1", "event_type_1"]:
        dl[c] = dl[c].astype("object")

    wk = pd.concat([w.assign(id=w["id"].astype(str), dept_id=w["dept_id"].astype(str),
                             store_id=w["store_id"].astype(str)) for w in weekly], ignore_index=True)
    for c in ["id", "dept_id", "store_id"]:
        wk[c] = wk[c].astype("category")
    rl = pd.concat(runs, ignore_index=True)

    class_mix = (
        s.groupby(["cat_id", "demand_class"], observed=True).size().rename("n_series").reset_index()
    )
    class_mix["share"] = class_mix["n_series"] / class_mix.groupby("cat_id")["n_series"].transform("sum")
    wday_idx = seasonality_index(dl, "wday")
    month_idx = seasonality_index(dl, "month")
    events = event_lift(dl, cfg.eda.event_window_weeks)
    snap = snap_lift(dl)
    elast = price_elasticity(wk, cfg.eda.fe_iterations)

    tables = {
        "series_stats": s, "daily_state_cat": dl, "class_mix": class_mix, "weekday_index": wday_idx,
        "month_index": month_idx, "event_lift": events, "snap_lift": snap, "elasticity": elast,
        "oos_runs": rl,
    }
    for name, t in tables.items():
        t.to_parquet(out_dir / f"{name}.parquet", index=False)

    rl = rl.merge(s[["id", "mean_daily"]], on="id", how="left")
    rl["hidden_units_est"] = rl["run_days"] * rl["mean_daily"].fillna(0)
    rl["kind"] = np.where(rl["run_days"] <= cfg.eda.short_run_max_days, "short_stockout", "long_gap")
    tables["oos_runs"] = rl
    rl.to_parquet(out_dir / "oos_runs.parquet", index=False)

    summary = _summary(s, rl, events, snap, elast)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))
    return summary


def _summary(s: pd.DataFrame, runs: pd.DataFrame, events: pd.DataFrame, snap: pd.DataFrame,
             elast: pd.DataFrame) -> dict:
    by_cat = s.groupby("cat_id")
    sold = s["units"].sum()
    return {
        "n_series": int(len(s)),
        "class_share_overall": s["demand_class"].value_counts(normalize=True).round(4).to_dict(),
        "zero_share_median_by_cat": by_cat["zero_share"].median().round(4).to_dict(),
        "mean_daily_median_by_cat": by_cat["mean_daily"].median().round(3).to_dict(),
        "series_with_any_oos_share_by_cat": by_cat["oos_days"].apply(lambda x: (x > 0).mean()).round(4).to_dict(),
        "oos_day_share_by_cat": (by_cat["oos_days"].sum() / by_cat["days_total"].sum()).round(4).to_dict(),
        "hidden_units_share_of_sold_by_cat": (by_cat["hidden_units_est"].sum() / by_cat["units"].sum()).round(4).to_dict(),
        "hidden_units_share_of_sold_overall": round(float(s["hidden_units_est"].sum() / sold), 4),
        "flagged_day_share_in_long_gaps": round(float(runs.loc[runs["kind"] == "long_gap", "run_days"].sum()
                                                    / runs["run_days"].sum()), 4) if len(runs) else None,
        "short_stockout_runs": int((runs["kind"] == "short_stockout").sum()) if len(runs) else 0,
        "long_gap_runs": int((runs["kind"] == "long_gap").sum()) if len(runs) else 0,
        "short_stockout_hidden_units_share_of_sold_by_cat": (
            runs.loc[runs["kind"] == "short_stockout"].groupby("cat_id")["hidden_units_est"].sum()
            / by_cat["units"].sum()).round(4).to_dict() if len(runs) else {},
        "short_stockout_hidden_units_share_of_sold_overall": round(float(
            runs.loc[runs["kind"] == "short_stockout", "hidden_units_est"].sum() / sold), 4) if len(runs) else None,
        "oos_run_days_median": float(runs["run_days"].median()) if len(runs) else None,
        "oos_run_days_p90": float(runs["run_days"].quantile(0.9)) if len(runs) else None,
        "event_lift_median_by_type": events.groupby("event_type")["lift"].median().round(4).to_dict() if len(events) else {},
        "snap_lift_median_by_cat": snap.groupby("cat_id")["lift_median"].mean().round(4).to_dict(),
        "elasticity_by_dept": elast.set_index("dept_id")["elasticity"].round(3).to_dict() if len(elast) else {},
    }
