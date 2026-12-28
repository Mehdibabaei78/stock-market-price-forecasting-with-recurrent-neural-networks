"""Final training: retrain the frozen setups with the 5 configured seeds (T6).

Reads artifacts/configs/final_configs.json (written by `tune`), trains each
chosen model on the train split, selects the best epoch on validation, and
saves checkpoints + histories under artifacts/models/{model}_L{L}/.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.eval.metrics import evaluate_returns
from src.models.recurrent import ModelConfig, build_model, count_parameters
from src.train.checkpoint import save_checkpoint
from src.train.tune import load_tuning_data
from src.train.trainer import TrainConfig, predict_scaled, train_model
from src.utils.config import resolve_path
from src.utils.seed import set_seed


def load_final_configs(path: str = "artifacts/configs/final_configs.json") -> dict:
    p = resolve_path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run `tune` first.")
    return json.loads(p.read_text(encoding="utf-8"))


def model_dir(model_type: str, seq_len: int) -> Path:
    return resolve_path(f"artifacts/models/{model_type}_L{seq_len}")


_FINAL: dict = {}


def _init_final_worker(cfg: dict, threads: int) -> None:
    import torch

    torch.set_num_threads(int(threads))
    _FINAL.clear()
    _FINAL.update(cfg=cfg, data={})


def _final_seed_task(task: dict) -> dict:
    """Train one (model, seed) inside a worker process and save its checkpoint."""
    cfg = _FINAL["cfg"]
    final = load_final_configs()
    model_type = str(task["model_type"])
    seed = int(task["seed"])
    spec = final["models"][model_type]
    L = int(spec["seq_len"])
    feature_set = spec["feature_set"]
    seq_lens = [int(x) for x in final["seq_lens"]]
    key = (feature_set, tuple(seq_lens))
    if key not in _FINAL["data"]:
        _FINAL["data"][key] = load_tuning_data(cfg, feature_set, seq_lens)
    by_len, f_sc, t_sc, cols, common = _FINAL["data"][key]
    assert cols == list(final["feature_cols"]), "Feature columns do not match the frozen config"
    train, val = by_len[L]["train"], by_len[L]["val"]
    out_dir = model_dir(model_type, L)
    out_dir.mkdir(parents=True, exist_ok=True)
    rmse_threshold = float(cfg.get("evaluation", {}).get("rmse_threshold_dollars", 5.0))

    ckpt_path = out_dir / f"seed{seed}.pt"
    resume = bool(task.get("resume", True))
    if resume and ckpt_path.exists():
        from src.train.checkpoint import load_checkpoint

        model, payload = load_checkpoint(ckpt_path)
        meta = payload.get("meta", {})
        pred_scaled = predict_scaled(model, val)
        pred_raw = t_sc.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
        val_m = evaluate_returns(val.y_raw, pred_raw, val.ref_close, rmse_threshold)
        return {
            "model": model_type, "seq_len": L, "seed": seed,
            "checkpoint": str(ckpt_path.relative_to(resolve_path("."))),
            "n_params": int(meta.get("n_params", 0)),
            "val_rmse_scaled": float(meta.get("val_rmse_scaled", float("nan"))),
            "val_rmse_dollars": float(val_m.rmse_dollars),
            "val_mae_dollars": float(val_m.mae_dollars),
            "val_skill": float(val_m.skill),
            "val_directional_accuracy": float(val_m.directional_accuracy),
            "best_epoch": int(meta.get("best_epoch", -1)),
            "epochs_run": int(meta.get("epochs_run", -1)),
            "wall_seconds": float(meta.get("wall_seconds", float("nan"))),
            "resumed": True,
        }

    tcfg = TrainConfig(**{**spec["train_config"], "seed": seed})
    mcfg = ModelConfig(**spec["model_config"])
    set_seed(seed)
    model = build_model(mcfg)
    n_params = count_parameters(model)
    t0 = time.time()
    res = train_model(model, train, val, tcfg, device=str(cfg["training"].get("device", "auto")))
    wall = time.time() - t0

    pred_scaled = predict_scaled(res.model, val)
    pred_raw = t_sc.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
    val_m = evaluate_returns(val.y_raw, pred_raw, val.ref_close, rmse_threshold)

    meta = {
        "model_type": model_type,
        "seq_len": L,
        "feature_set": feature_set,
        "feature_cols": cols,
        "seed": seed,
        "scaler_dir": f"artifacts/scalers/{feature_set}",
        "val_rmse_scaled": float(res.best_val_rmse),
        "val_rmse_dollars": float(val_m.rmse_dollars),
        "val_mae_dollars": float(val_m.mae_dollars),
        "val_skill": float(val_m.skill),
        "val_directional_accuracy": float(val_m.directional_accuracy),
        "wall_seconds": round(wall, 2),
        "best_epoch": int(res.best_epoch),
        "epochs_run": int(res.epochs_run),
        "n_params": int(n_params),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_config": tcfg.to_dict(),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "common_target_dates": {
            "val": [str(np.datetime64(d, "D")) for d in common["val"]],
            "test": [str(np.datetime64(d, "D")) for d in common["test"]],
        },
    }
    save_checkpoint(ckpt_path, res.model, meta=meta, history=res.history)
    pd.DataFrame(res.history).to_csv(out_dir / f"history_seed{seed}.csv", index=False)
    return {
        "model": model_type, "seq_len": L, "seed": seed,
        "checkpoint": str(ckpt_path.relative_to(resolve_path("."))),
        "n_params": n_params,
        "val_rmse_scaled": float(res.best_val_rmse),
        "val_rmse_dollars": float(val_m.rmse_dollars),
        "val_mae_dollars": float(val_m.mae_dollars),
        "val_skill": float(val_m.skill),
        "val_directional_accuracy": float(val_m.directional_accuracy),
        "best_epoch": int(res.best_epoch), "epochs_run": int(res.epochs_run),
        "wall_seconds": round(wall, 2), "resumed": False,
    }


def train_final(cfg: dict, models: list[str] | None = None, device: str | None = None,
                verbose: bool = True, jobs: int = 1, threads_per_job: int = 4) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    final = load_final_configs()
    seeds = [int(s) for s in final["retrain_seeds"]]
    tasks = [
        {"model_type": mt, "seed": seed}
        for mt in (models or list(final["models"])) for seed in seeds
    ]
    rows = []
    if jobs <= 1:
        _init_final_worker(cfg, threads_per_job)
        for task in tasks:
            row = _final_seed_task(task)
            rows.append(row)
            if verbose:
                print(f"{row['model']} L={row['seq_len']} seed={row['seed']} "
                      f"val_rmse_scaled={row['val_rmse_scaled']:.4f} "
                      f"val_rmse_$={row['val_rmse_dollars']:.3f} best_epoch={row['best_epoch']} "
                      f"run={row['epochs_run']} {row['wall_seconds']:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs, initializer=_init_final_worker,
                                 initargs=(cfg, threads_per_job)) as ex:
            futures = [ex.submit(_final_seed_task, t) for t in tasks]
            for fut in as_completed(futures):
                row = fut.result()
                rows.append(row)
                if verbose:
                    print(f"{row['model']} L={row['seq_len']} seed={row['seed']} "
                          f"val_rmse_scaled={row['val_rmse_scaled']:.4f} "
                          f"val_rmse_$={row['val_rmse_dollars']:.3f} best_epoch={row['best_epoch']} "
                          f"run={row['epochs_run']} {row['wall_seconds']:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    out_csv = resolve_path("artifacts/models/train_summary.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_csv.exists():
        old = pd.read_csv(out_csv)
        old = old[~old.set_index(["model", "seed"]).index.isin(df.set_index(["model", "seed"]).index)]
        df = pd.concat([old, df], ignore_index=True).sort_values(["model", "seed"])
    df.to_csv(out_csv, index=False)
    return df
