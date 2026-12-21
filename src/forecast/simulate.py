"""Milestone 5: replay each test window as a store would run it, to turn forecasts into stock decisions.

Policy (per item-store, every day of the 28-day test window):
    1. Morning: orders placed `lead_time_days` ago arrive and go on the shelf.
    2. The store orders up to S = sum of the chosen daily quantile over the next L+1 days
       (today plus the lead time: what must last until the order placed tomorrow lands),
       rounded up to whole units. Order = S - on hand - on order, if positive.
    3. Customers buy min(on hand, demand). Demand that finds an empty shelf is lost.

Opening stock = P50 forecast summed over the first L+1 days, rounded up, so every
policy starts from the same neutral point. Orders that would land after the window
ends are not placed, because they could not affect any measured day.

Two simplifications that change the numbers, stated so they can be defended:
- Demand is recorded sales. On days the shelf was empty in the real data, true demand
  was higher, so every fill rate here is a little optimistic.
- Summing daily P90s gives more than the P90 of the 3-day total (bad days rarely all
  line up), so a P90 policy reaches above 90% fill rate. The achieved fill rate is
  reported beside every target level for that reason.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from forecast.config import Config
from forecast.quantiles import col


@dataclass
class SimResult:
    sold: np.ndarray       # (n, H) units sold
    lost: np.ndarray       # (n, H) demand that found an empty shelf
    on_hand: np.ndarray    # (n, H) end-of-day stock
    ordered: np.ndarray    # (n, H) units ordered each day
    received: np.ndarray   # (n, H) units arriving each morning
    start: np.ndarray      # (n,) opening stock


def simulate(demand: np.ndarray, q: np.ndarray, q_start: np.ndarray, lead_time: int) -> SimResult:
    """Order-up-to policy with lost sales. demand, q, q_start: (n_series, H) daily values."""
    n, h = demand.shape
    cover = lead_time + 1
    start = np.ceil(q_start[:, :cover].sum(axis=1) - 1e-9)
    stock = start.copy()
    arrivals = np.zeros((n, h + cover))
    sold, lost, on_hand, ordered, received = (np.zeros((n, h)) for _ in range(5))
    for t in range(h):
        received[:, t] = arrivals[:, t]
        stock += arrivals[:, t]
        if t + lead_time < h:
            target = np.ceil(q[:, t : t + cover].sum(axis=1) - 1e-9)
            position = stock + arrivals[:, t + 1 : t + lead_time].sum(axis=1)
            order = np.maximum(0.0, target - position)
            arrivals[:, t + lead_time] += order
            ordered[:, t] = order
        sold[:, t] = np.minimum(stock, demand[:, t])
        lost[:, t] = demand[:, t] - sold[:, t]
        stock -= sold[:, t]
        on_hand[:, t] = stock
    return SimResult(sold, lost, on_hand, ordered, received, start)


def kpis(demand: np.ndarray, r: SimResult) -> dict[str, float]:
    """Business measures over a set of series and days."""
    d = demand.sum()
    return {
        "demand_units": float(d),
        "fill_rate": float(r.sold.sum() / d) if d else np.nan,
        "stockout_day_share": float((r.lost > 0).mean()),        # item-days with some demand unmet
        "lost_units": float(r.lost.sum()),
        "avg_stock_units": float(r.on_hand.mean()),               # end-of-day units per item
        "days_of_cover": float(r.on_hand.sum() / d) if d else np.nan,  # average stock / average daily demand
        "units_ordered": float(r.ordered.sum()),
        "end_stock_units": float(r.on_hand[:, -1].sum()),
    }


def matched_stock(summary: pd.DataFrame, model: str, baseline: str) -> pd.DataFrame:
    """For each level of `model`: days of cover the baseline needs to reach the same fill rate.

    Linear interpolation along the baseline's curve; blank if the fill rate is outside its range.
    """
    rows = []
    for cat, g in summary.groupby("cat_id"):
        b = g[g["model"] == baseline].sort_values("fill_rate")
        for _, m in g[g["model"] == model].iterrows():
            fr = m["fill_rate"]
            inside = b["fill_rate"].min() <= fr <= b["fill_rate"].max()
            need = float(np.interp(fr, b["fill_rate"], b["days_of_cover"])) if inside else np.nan
            rows.append({"cat_id": cat, "level": m["level"], "fill_rate": fr,
                         f"{model}_days_of_cover": m["days_of_cover"], f"{baseline}_days_of_cover": need,
                         "stock_saving_pct": 100 * (1 - m["days_of_cover"] / need) if inside else np.nan})
    return pd.DataFrame(rows)


def run_simulation(cfg: Config, sample: bool = False) -> dict:
    sfx = "_sample" if sample else ""
    q_dir = cfg.paths.outputs_dir / f"quantiles{sfx}"
    out_dir = cfg.paths.outputs_dir / f"simulation{sfx}"
    out_dir.mkdir(parents=True, exist_ok=True)
    sim = cfg.simulation
    levels = sorted(sim.service_levels)
    missing = [lv for lv in levels if lv not in cfg.quantiles]
    if missing:
        raise ValueError(f"service levels {missing} have no quantile model; add them to `quantiles`")
    h = cfg.backtest.horizon

    rows = []
    for k in range(1, len(cfg.backtest.cutoffs) + 1):
        path = q_dir / f"preds_fold{k}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `python -m forecast quantiles` first.")
        p = pd.read_parquet(path)
        ids = p["id"].to_numpy()[::h]
        assert (p["id"].to_numpy().reshape(-1, h) == ids[:, None]).all(), "rows must be series x 28 days"
        grid = lambda c: p[c].to_numpy(np.float64).reshape(-1, h)  # noqa: E731
        demand = grid("actual")
        cats = pd.Series(ids).str.split("_").str[0].to_numpy()
        for model in sim.models:
            q_start = grid(col(model, sim.start_stock_level))
            for lv in levels:
                r = simulate(demand, grid(col(model, lv)), q_start, sim.lead_time_days)
                for cat in ["ALL", *sorted(set(cats))]:
                    m = slice(None) if cat == "ALL" else cats == cat
                    part = SimResult(*(getattr(r, f)[m] for f in SimResult.__dataclass_fields__))
                    rows.append({"fold": k, "model": model, "level": lv, "cat_id": cat,
                                 **kpis(demand[m], part)})
        print(f"Fold {k}: simulated {len(ids):,} series x {len(sim.models)} models x {len(levels)} levels",
              flush=True)

    by_fold = pd.DataFrame(rows)
    # Pool the three windows: sum units, then form ratios (a ratio of means, not a mean of ratios).
    s = by_fold.groupby(["model", "level", "cat_id"], as_index=False).agg(
        demand_units=("demand_units", "sum"), lost_units=("lost_units", "sum"),
        units_ordered=("units_ordered", "sum"), stockout_day_share=("stockout_day_share", "mean"),
        avg_stock_units=("avg_stock_units", "mean"), end_stock_units=("end_stock_units", "mean"))
    stock_days = by_fold.assign(sd=by_fold["days_of_cover"] * by_fold["demand_units"]) \
        .groupby(["model", "level", "cat_id"])["sd"].sum().to_numpy()
    s["fill_rate"] = 1 - s["lost_units"] / s["demand_units"]
    s["days_of_cover"] = stock_days / s["demand_units"]
    summary = s[["model", "level", "cat_id", "fill_rate", "stockout_day_share", "avg_stock_units",
                 "days_of_cover", "units_ordered", "lost_units", "demand_units", "end_stock_units"]]
    matched = matched_stock(summary, "lgb", sim.baseline_model)

    by_fold.to_csv(out_dir / "by_fold.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    matched.to_csv(out_dir / "matched_stock.csv", index=False)
    lgb_all = summary[(summary["model"] == "lgb") & (summary["cat_id"] == "ALL")].set_index("level")
    results = {
        "lgb_all": {str(lv): {k: float(lgb_all.loc[lv, k]) for k in ("fill_rate", "stockout_day_share",
                                                                    "days_of_cover", "avg_stock_units")}
                    for lv in levels},
        "stock_saving_vs_baseline_pct": {f"{r.cat_id}_p{round(r.level * 100)}": (
            None if np.isnan(r.stock_saving_pct) else float(r.stock_saving_pct)) for r in matched.itertuples()},
    }
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    pd.set_option("display.width", 160)
    print(summary[summary["cat_id"] == "ALL"].round(4).to_string(index=False))
    print(matched.round(3).to_string(index=False))
    return results
