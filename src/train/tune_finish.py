"""Finish tuning: ablation + selection from an existing trials.csv.

Used when the random search already completed and only the ablation/selection
step needs to run (it reuses the saved trial log).
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.train.tune import ablation_and_selection
from src.utils.config import apply_overrides, load_config, resolve_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--threads-per-job", dest="threads_per_job", type=int, default=4)
    ap.add_argument("--tickers", default=None)
    args = ap.parse_args(argv)
    cfg = apply_overrides(load_config(args.config), {"tickers": args.tickers})
    trials = pd.read_csv(resolve_path("artifacts/tuning/trials.csv"))
    ablation_and_selection(cfg, trials, jobs=args.jobs,
                           threads_per_job=args.threads_per_job)
    print("Final configs frozen in artifacts/configs/final_configs.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
