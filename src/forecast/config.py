"""Load configs/config.yaml into typed dataclasses.

Every setting the pipeline uses comes from the YAML file, so a reviewer can
see all choices (cutoffs, lags, stockout rule, service levels) in one place.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class Paths:
    raw_dir: Path
    processed_dir: Path
    long_parquet: Path
    outputs_dir: Path
    reports_dir: Path


@dataclass(frozen=True)
class RawFiles:
    sales: str
    calendar: str
    prices: str


@dataclass(frozen=True)
class Backtest:
    cutoffs: list[int]
    horizon: int


@dataclass(frozen=True)
class Stockout:
    min_run_days: int
    min_recent_mean: float
    recent_window: int


@dataclass(frozen=True)
class Eda:
    adi_threshold: float
    cv2_threshold: float
    event_window_weeks: int
    fe_iterations: int
    short_run_max_days: int


@dataclass(frozen=True)
class Features:
    lags: list[int]
    rolling_windows: list[int]
    rolling_shift: int


@dataclass(frozen=True)
class Model:
    scope: str
    train_window_days: int
    valid_days: int
    refit: bool
    num_boost_round: int
    early_stopping_rounds: int
    compare_keep_oos: bool
    lgb_params: dict[str, Any]


@dataclass(frozen=True)
class Simulation:
    lead_time_days: int
    service_levels: list[float]
    start_stock_level: float
    models: list[str]
    baseline_model: str


@dataclass(frozen=True)
class Sample:
    store_id: str
    cat_id: str


@dataclass(frozen=True)
class Config:
    seed: int
    paths: Paths
    raw_files: RawFiles
    backtest: Backtest
    stockout: Stockout
    eda: Eda
    features: Features
    model: Model
    quantiles: list[float]
    baseline_error_origins: int
    simulation: Simulation
    sample: Sample


def _resolve(p: str, root: Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else root / path


def load_config(path: str | Path | None = None, root: Path | None = None) -> Config:
    """Read the YAML config. Relative paths are resolved against the project root."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    root = root or PROJECT_ROOT
    with open(cfg_path, encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    paths = Paths(**{k: _resolve(v, root) for k, v in raw["paths"].items()})
    return Config(
        seed=int(raw["seed"]),
        paths=paths,
        raw_files=RawFiles(**raw["raw_files"]),
        backtest=Backtest(**raw["backtest"]),
        stockout=Stockout(**raw["stockout"]),
        eda=Eda(**raw["eda"]),
        features=Features(**raw["features"]),
        model=Model(**raw["model"]),
        quantiles=list(raw["quantiles"]),
        baseline_error_origins=int(raw["baseline_error_origins"]),
        simulation=Simulation(**raw["simulation"]),
        sample=Sample(**raw["sample"]),
    )
