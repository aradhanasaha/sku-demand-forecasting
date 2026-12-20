"""Milestone 1: load raw M5 files, melt to long format, clean, flag stockouts, save Parquet.

Pipeline per store (series never span stores, so each store is independent):
    melt -> drop leading zeros -> flag probable stockouts -> join calendar -> join prices

Working one store at a time keeps peak memory near 1/10 of the full table
(about 5.9M rows per store instead of 59M), which matters on an 8-16 GB laptop.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from forecast.config import Config, Stockout

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
CAL_KEEP = ["date", "wm_yr_wk", "wday", "month", "year", "event_name_1", "event_type_1"]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Download the M5 data from "
            "https://www.kaggle.com/competitions/m5-forecasting-accuracy/data "
            f"(accept the competition rules first) and unzip it into {path.parent}."
        )
    return path


def load_calendar(cfg: Config) -> pd.DataFrame:
    """Calendar indexed by day number (d_1 -> 1). Small (1,969 rows)."""
    cal = pd.read_csv(_require(cfg.paths.raw_dir / cfg.raw_files.calendar), parse_dates=["date"])
    cal["d"] = cal["d"].str[2:].astype(np.int16)
    cal = cal.sort_values("d").reset_index(drop=True)
    if not (cal["d"].to_numpy() == np.arange(1, len(cal) + 1)).all():
        raise ValueError("calendar.csv days are not a contiguous d_1..d_N sequence")
    cal["wm_yr_wk"] = cal["wm_yr_wk"].astype(np.int16)
    cal["wday"] = cal["wday"].astype(np.int8)
    cal["month"] = cal["month"].astype(np.int8)
    cal["year"] = cal["year"].astype(np.int16)
    for c in ["event_name_1", "event_type_1"]:
        cal[c] = cal[c].astype("category")
    for c in [c for c in cal.columns if c.startswith("snap_")]:
        cal[c] = cal[c].astype(np.int8)
    return cal


def load_prices(cfg: Config) -> pd.DataFrame:
    return pd.read_csv(
        _require(cfg.paths.raw_dir / cfg.raw_files.prices),
        dtype={
            "store_id": "category",
            "item_id": "category",
            "wm_yr_wk": np.int16,
            "sell_price": np.float32,
        },
    )


def load_sales(cfg: Config, sample: bool = False) -> pd.DataFrame:
    """Wide sales table (one row per series). int16 is enough: max daily sales in M5 is < 800."""
    path = _require(cfg.paths.raw_dir / cfg.raw_files.sales)
    header = pd.read_csv(path, nrows=0).columns
    dtypes: dict[str, object] = {c: "category" for c in ID_COLS}
    dtypes.update({c: np.int16 for c in header if c.startswith("d_")})
    wide = pd.read_csv(path, dtype=dtypes)
    if sample:
        keep = (wide["store_id"] == cfg.sample.store_id) & (wide["cat_id"] == cfg.sample.cat_id)
        wide = wide.loc[keep].reset_index(drop=True)
        if wide.empty:
            raise ValueError(f"Sample filter {cfg.sample} matched no series")
    return wide


# --------------------------------------------------------------------------- #
# Transforms (pure functions on DataFrames, unit-tested on synthetic data)
# --------------------------------------------------------------------------- #
def melt_sales(wide: pd.DataFrame) -> pd.DataFrame:
    """Wide (series x d_N) -> long, ordered by series then day.

    Done with numpy repeat/tile instead of pd.melt: same result, far less memory,
    and the series-then-day ordering is guaranteed (later steps rely on it).
    """
    d_cols = [c for c in wide.columns if c.startswith("d_")]
    days = np.array([int(c[2:]) for c in d_cols], dtype=np.int16)
    n, t = len(wide), len(d_cols)
    out: dict[str, object] = {}
    for c in ID_COLS:
        col = wide[c]
        if isinstance(col.dtype, pd.CategoricalDtype):
            out[c] = pd.Categorical.from_codes(
                np.repeat(col.cat.codes.to_numpy(), t), dtype=col.dtype
            )
        else:
            out[c] = np.repeat(col.to_numpy(), t)
    out["d"] = np.tile(days, n)
    out["sales"] = wide[d_cols].to_numpy(dtype=np.int16).reshape(-1)
    return pd.DataFrame(out)


def _series_boundary(long: pd.DataFrame) -> np.ndarray:
    """True on the first row of each series (input must be ordered by series)."""
    codes = long["id"].cat.codes.to_numpy() if hasattr(long["id"], "cat") else long["id"].to_numpy()
    b = np.ones(len(long), dtype=bool)
    b[1:] = codes[1:] != codes[:-1]
    return b


def drop_leading_zeros(long: pd.DataFrame) -> pd.DataFrame:
    """Drop days before each series' first sale.

    Items enter the catalogue on different dates. Zeros before launch are not
    demand, and keeping them would teach the model that new items sell nothing.
    Series that never sell are removed entirely.
    """
    started = (long["sales"] > 0).astype(np.int8).groupby(long["id"], observed=True).cummax()
    return long.loc[started.to_numpy() == 1].reset_index(drop=True)


def flag_stockouts(long: pd.DataFrame, rule: Stockout) -> pd.DataFrame:
    """Add `oos_flag` (int8): 1 on days that are probably out-of-stock, not zero demand.

    Rule: a run of >= rule.min_run_days consecutive zero-sales days, in a series
    that sold >= rule.min_recent_mean units/day on average over the
    rule.recent_window days just before the run started. A steady seller going
    silent for a week is far more likely to be off the shelf than unwanted.
    If the series has fewer than recent_window days of history before the run,
    the run is not flagged (not enough evidence).

    Input must be ordered by series then day with no gaps inside a series.
    """
    n = len(long)
    out = long.copy()
    if n == 0:
        out["oos_flag"] = np.zeros(0, dtype=np.int8)
        return out

    sales = long["sales"].to_numpy().astype(np.int64)
    day = long["d"].to_numpy().astype(np.int64)
    boundary = _series_boundary(long)
    if not (np.diff(day)[~boundary[1:]] == 1).all():
        raise ValueError("flag_stockouts needs rows ordered by series then day, with no gaps")

    idx = np.arange(n)
    series_start = np.maximum.accumulate(np.where(boundary, idx, 0))
    pos = idx - series_start  # day position within the series, 0-based

    # Mean sales over the `w` days strictly before each row (prefix-sum trick).
    w = rule.recent_window
    csum = np.concatenate([[0], np.cumsum(sales)])
    recent_mean = np.full(n, np.nan)
    ok = pos >= w
    recent_mean[ok] = (csum[idx[ok]] - csum[idx[ok] - w]) / w

    # Runs of equal zero/non-zero state within a series.
    is_zero = sales == 0
    change = boundary.copy()
    change[1:] |= is_zero[1:] != is_zero[:-1]
    run_id = np.cumsum(change) - 1
    run_len = np.bincount(run_id)[run_id]
    run_start_mean = recent_mean[np.flatnonzero(change)][run_id]

    flag = (
        is_zero
        & (run_len >= rule.min_run_days)
        & (np.nan_to_num(run_start_mean, nan=-1.0) >= rule.min_recent_mean)
    )
    out["oos_flag"] = flag.astype(np.int8)
    return out


def join_calendar(long: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Attach calendar columns by day number, plus `snap` for each row's own state."""
    out = long.copy()
    take = long["d"].to_numpy().astype(np.int64) - 1  # calendar is d_1..d_N in order
    for c in CAL_KEEP:
        out[c] = cal[c].array.take(take)
    snap = np.zeros(len(long), dtype=np.int8)
    states = long["state_id"].astype(str).to_numpy()
    for state in np.unique(states):
        m = states == state
        snap[m] = cal[f"snap_{state}"].to_numpy()[take[m]]
    out["snap"] = snap
    return out


def join_prices(long: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Left-join weekly sell price. NaN price = item not on sale that week (kept, not dropped)."""
    p = prices[["store_id", "item_id", "wm_yr_wk", "sell_price"]].copy()
    # Align categories so the merge keys stay categorical (no costly object upcast).
    for c in ["store_id", "item_id"]:
        p[c] = pd.Categorical(p[c].astype(str), dtype=long[c].dtype)
    p = p.dropna(subset=["store_id", "item_id"])
    out = long.merge(p, on=["store_id", "item_id", "wm_yr_wk"], how="left", sort=False)
    out["sell_price"] = out["sell_price"].astype(np.float32)
    return out


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
@dataclass
class BuildStats:
    rows_melted: int = 0
    rows_final: int = 0
    series_total: int = 0
    series_kept: int = 0
    oos_days: int = 0
    missing_price_days: int = 0
    date_min: str | None = None
    date_max: str | None = None
    by_cat: dict[str, dict[str, int]] = field(default_factory=dict)

    def add_cat(self, cat: str, rows: int, oos: int) -> None:
        d = self.by_cat.setdefault(cat, {"rows": 0, "oos_days": 0})
        d["rows"] += rows
        d["oos_days"] += oos


def process_store(wide_store: pd.DataFrame, cal: pd.DataFrame, prices: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    long = melt_sales(wide_store)
    long = drop_leading_zeros(long)
    long = flag_stockouts(long, cfg.stockout)
    long = join_calendar(long, cal)
    long = join_prices(long, prices)
    return long


def output_path(cfg: Config, sample: bool) -> Path:
    p = cfg.paths.long_parquet
    return p.with_name(p.stem + "_sample" + p.suffix) if sample else p


def build_long(cfg: Config, sample: bool = False) -> BuildStats:
    """Build data/processed/long.parquet (a dataset partitioned by store_id) and print summary stats."""
    cal = load_calendar(cfg)
    prices = load_prices(cfg)
    wide = load_sales(cfg, sample=sample)

    out_dir = output_path(cfg, sample)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    stats = BuildStats(series_total=len(wide))
    n_days = sum(c.startswith("d_") for c in wide.columns)
    stores = [s for s in wide["store_id"].cat.categories if (wide["store_id"] == s).any()]

    for store in stores:
        ws = wide.loc[wide["store_id"] == store]
        long = process_store(ws, cal, prices, cfg)

        stats.rows_melted += len(ws) * n_days
        stats.rows_final += len(long)
        stats.series_kept += long["id"].nunique()
        stats.oos_days += int(long["oos_flag"].sum())
        stats.missing_price_days += int(long["sell_price"].isna().sum())
        dmin, dmax = long["date"].min(), long["date"].max()
        stats.date_min = min(filter(None, [stats.date_min, str(dmin.date())]))
        stats.date_max = max(filter(None, [stats.date_max, str(dmax.date())]))
        for cat, g in long.groupby("cat_id", observed=True):
            stats.add_cat(str(cat), len(g), int(g["oos_flag"].sum()))

        table = pa.Table.from_pandas(long, preserve_index=False)
        pq.write_to_dataset(table, root_path=str(out_dir), partition_cols=["store_id"])
        print(f"  {store}: {len(long):,} rows written")
        del long, table

    _report(stats, out_dir, cfg, sample)
    return stats


def _report(stats: BuildStats, out_dir: Path, cfg: Config, sample: bool) -> None:
    pct = lambda a, b: 100.0 * a / b if b else 0.0  # noqa: E731
    lines = [
        f"Output:               {out_dir}",
        f"Series in raw file:   {stats.series_total:,}",
        f"Series kept:          {stats.series_kept:,} (others never sold)",
        f"Rows after melt:      {stats.rows_melted:,}",
        f"Rows after dropping leading zeros: {stats.rows_final:,} "
        f"({pct(stats.rows_melted - stats.rows_final, stats.rows_melted):.1f}% removed)",
        f"Date range:           {stats.date_min} to {stats.date_max}",
        f"Missing-price days:   {stats.missing_price_days:,} ({pct(stats.missing_price_days, stats.rows_final):.2f}%)",
        f"oos_flag days:        {stats.oos_days:,} ({pct(stats.oos_days, stats.rows_final):.2f}% of series-days)",
    ]
    for cat, d in sorted(stats.by_cat.items()):
        lines.append(f"  oos share {cat:<10} {pct(d['oos_days'], d['rows']):.2f}% of {d['rows']:,} rows")
    print("\n".join(lines))

    cfg.paths.outputs_dir.mkdir(parents=True, exist_ok=True)
    name = "data_summary_sample.json" if sample else "data_summary.json"
    with open(cfg.paths.outputs_dir / name, "w", encoding="utf-8") as f:
        json.dump(stats.__dict__, f, indent=2)


# --------------------------------------------------------------------------- #
# Reading the processed table back
# --------------------------------------------------------------------------- #
LONG_COLS = [
    "id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "d", "date", "wday", "month", "year",
    "wm_yr_wk", "event_name_1", "event_type_1", "snap", "sell_price", "sales", "oos_flag",
]


def list_stores(path: Path) -> list[str]:
    return sorted(p.name.split("=", 1)[1] for p in path.glob("store_id=*"))


def load_long_store(path: Path, store: str) -> pd.DataFrame:
    """One store's rows from the partitioned Parquet, ordered by series then day."""
    df = pd.read_parquet(path / f"store_id={store}")
    df["store_id"] = pd.Categorical([store] * len(df))
    for c in ["id", "item_id", "dept_id", "cat_id", "state_id"]:
        df[c] = df[c].astype("category")
    return df.sort_values(["id", "d"], kind="stable").reset_index(drop=True)[LONG_COLS]
