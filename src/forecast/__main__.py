"""Command-line entry point: `python -m forecast <step> [--sample] [--config PATH]`."""

from __future__ import annotations

import argparse
import sys

from forecast.config import load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="forecast", description=__doc__)
    parser.add_argument("step", choices=["data", "eda", "train", "quantiles", "simulate"])
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run on one store and one category (set in config) for fast iteration.",
    )
    parser.add_argument("--config", default=None, help="Path to a config YAML.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)

    if args.step == "data":
        from forecast.data import build_long

        build_long(cfg, sample=args.sample)
    elif args.step == "eda":
        from forecast.eda import run_eda

        run_eda(cfg, sample=args.sample)
    elif args.step == "train":
        from forecast.backtest import run_backtest

        run_backtest(cfg, sample=args.sample)
    elif args.step == "quantiles":
        from forecast.quantiles import run_quantiles

        run_quantiles(cfg, sample=args.sample)
    else:
        print(f"Step '{args.step}' is built in a later milestone.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
