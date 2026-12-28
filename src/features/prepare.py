"""Build features for all tickers, fit train-only scalers and save both."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.download import cache_paths, load_raw_file
from src.data.split import validate_splits
from src.features.indicators import FEATURE_GROUPS, compute_features, feature_columns
from src.features.sequences import fit_scalers, save_scalers
from src.utils.config import PROJECT_ROOT, resolve_path


def processed_feature_path(cfg: dict, ticker: str) -> Path:
    return resolve_path(cfg["data"]["processed_dir"]) / f"features_{ticker.upper()}.csv"


def scaler_dir(cfg: dict, feature_set: str) -> Path:
    return resolve_path("artifacts/scalers") / feature_set


def load_raw_frames(cfg: dict) -> dict[str, pd.DataFrame]:
    raw_dir = resolve_path(cfg["data"]["raw_dir"])
    start, end = str(cfg["data"]["start"]), str(cfg["data"]["end"])
    frames = {}
    for t in cfg["data"]["tickers"]:
        csv_path, _ = cache_paths(raw_dir, t, start, end)
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Raw data for {t} not found in cache: {csv_path}. Run `download` first."
            )
        frames[t.upper()] = load_raw_file(csv_path)
    return frames


def load_processed_features(cfg: dict, tickers: list[str] | None = None) -> dict[str, pd.DataFrame]:
    tickers = tickers or cfg["data"]["tickers"]
    out = {}
    for t in tickers:
        p = processed_feature_path(cfg, t)
        if not p.exists():
            raise FileNotFoundError(f"Features for {t} not found: {p}. Run `prepare` first.")
        df = pd.read_csv(p, parse_dates=["date", "target_date"])
        df["ticker"] = df["ticker"].astype(str)
        out[t.upper()] = df
    return out


def prepare(cfg: dict) -> dict:
    """Compute features, save processed CSVs and train-only scalers for each feature set."""
    validate_splits(cfg["splits"])
    frames = load_raw_frames(cfg)
    features = {t: compute_features(df) for t, df in frames.items()}

    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    for t, df in features.items():
        df.to_csv(processed_feature_path(cfg, t), index=False, date_format="%Y-%m-%d")

    train_end = str(cfg["splits"]["train"][1])
    summary = {"tickers": {}, "scalers": {}}
    for t, df in features.items():
        cols = feature_columns("all")
        valid = df[cols].notna().all(axis=1)
        summary["tickers"][t] = {
            "rows": int(len(df)),
            "warmup_rows_dropped": int((~valid).sum()),
            "first_valid_date": df.loc[valid, "date"].min().strftime("%Y-%m-%d"),
        }

    for fset in FEATURE_GROUPS:
        cols = feature_columns(fset)
        f_scaler, t_scaler = fit_scalers(features, cols, train_end)
        out_dir = scaler_dir(cfg, fset)
        save_scalers(f_scaler, t_scaler, cols, out_dir)
        summary["scalers"][fset] = {
            "features": len(cols),
            "feature_mean": np.round(f_scaler.mean_, 6).tolist(),
            "target_mean": float(t_scaler.mean_[0]),
            "target_scale": float(t_scaler.scale_[0]),
        }

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tickers": list(features.keys()),
        "data_start": str(cfg["data"]["start"]),
        "data_end": str(cfg["data"]["end"]),
        "splits": cfg["splits"],
        "feature_sets": list(FEATURE_GROUPS),
        "seq_lens": list(cfg.get("seq_lens", [10, 20, 60])),
        "seed": int(cfg.get("seed", 42)),
        "scaler_fit": "train only (features on train days t, targets with target_date in train)",
        "summary": summary,
    }
    resolve_path("artifacts/scalers").mkdir(parents=True, exist_ok=True)
    resolve_path("artifacts/scalers/manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
