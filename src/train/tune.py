"""Random-search tuning, sequence-length comparison and feature ablation (T5).

- 20 random trials per model type (rnn, lstm) and sequence length (10, 20, 60).
- Both model types share the same search space: for a given (seq_len, trial)
  they receive the same sampled hyperparameters, so the comparison is paired.
- Selection metric: validation RMSE of the scaled next-day return, on the
  validation target dates common to all sequence lengths.
- Every trial is appended to artifacts/tuning/trials.csv and its learning curve
  to artifacts/tuning/histories/.
- Feature ablation on validation: (a) returns_volume vs (b) all features, with
  the chosen setup per model type, same seeds.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.metrics import evaluate_returns
from src.features.indicators import FEATURE_GROUPS
from src.features.prepare import load_processed_features
from src.features.sequences import (
    build_datasets, common_target_dates, load_scalers, restrict_to_dates,
)
from src.models.recurrent import ModelConfig, build_model, count_parameters
from src.train.trainer import TrainConfig, predict_scaled, resolve_device, train_model
from src.utils.config import resolve_path
from src.utils.seed import set_seed


def sample_hyperparams(rng: np.random.Generator, space: dict, losses: list[str]) -> dict:
    lr_min, lr_max = float(space["lr_min"]), float(space["lr_max"])
    return {
        "hidden_size": int(rng.choice(space["hidden_size"])),
        "num_layers": int(rng.choice(space["num_layers"])),
        "dropout": float(rng.choice(space["dropout"])),
        "lr": float(10 ** rng.uniform(np.log10(lr_min), np.log10(lr_max))),
        "weight_decay": float(rng.choice(space["weight_decay"])),
        "batch_size": int(rng.choice(space["batch_size"])),
        "loss": str(rng.choice(losses)),
    }


def load_tuning_data(cfg: dict, feature_set: str, seq_lens: list[int]):
    """Datasets per length, with validation and test restricted to common dates."""
    feats = load_processed_features(cfg)
    f_sc, t_sc, cols = load_scalers(resolve_path(f"artifacts/scalers/{feature_set}"))
    by_len = {
        L: build_datasets(feats, cols, L, cfg["splits"], f_sc, t_sc) for L in seq_lens
    }
    common = common_target_dates(by_len)
    for L in seq_lens:
        for split in ("val", "test"):
            by_len[L][split] = restrict_to_dates(by_len[L][split], common[split])
    return by_len, f_sc, t_sc, cols, common


def _make_train_config(tcfg_base: dict, hp: dict, seed: int, max_epochs: int | None) -> TrainConfig:
    return TrainConfig(
        loss=str(hp["loss"]),
        huber_delta=float(tcfg_base.get("huber_delta", 1.0)),
        lr=float(hp["lr"]),
        weight_decay=float(hp["weight_decay"]),
        batch_size=int(hp["batch_size"]),
        max_epochs=int(max_epochs or tcfg_base["max_epochs"]),
        patience=int(tcfg_base["patience"]),
        min_delta=float(tcfg_base.get("min_delta", 0.0)),
        clip_norm=float(tcfg_base.get("clip_norm", 1.0)),
        lr_factor=float(tcfg_base.get("lr_factor", 0.5)),
        lr_patience=int(tcfg_base.get("lr_patience", 5)),
        min_lr=float(tcfg_base.get("min_lr", 1e-6)),
        seed=seed,
    )


# --------------------------- trial worker ---------------------------
_WORKER: dict = {}


def _init_worker(cfg: dict, feature_set: str, device: str, threads: int) -> None:
    import torch

    torch.set_num_threads(int(threads))
    _WORKER.clear()
    _WORKER.update(cfg=cfg, feature_set=feature_set, device=device, data={})


def _worker_len_data(seq_len: int, feature_set: str | None = None):
    feature_set = feature_set or _WORKER["feature_set"]
    key = (feature_set, seq_len)
    if key not in _WORKER["data"]:
        by_len, f_sc, t_sc, cols, _ = load_tuning_data(_WORKER["cfg"], feature_set, [seq_len])
        _WORKER["data"][key] = (by_len[seq_len], t_sc, cols)
    return _WORKER["data"][key]


def _run_trial_task(task: dict) -> tuple[dict, pd.DataFrame]:
    """Train one trial inside a worker process and return its row and history."""
    feature_set = str(task.get("feature_set") or _WORKER["feature_set"])
    ds, t_sc, cols = _worker_len_data(int(task["seq_len"]), feature_set)
    model_type = str(task["model_type"])
    seed = int(task["seed"])
    hp = task["hp"]
    mcfg = ModelConfig(
        model_type=model_type, input_size=len(cols),
        hidden_size=int(hp["hidden_size"]), num_layers=int(hp["num_layers"]),
        dropout=float(hp["dropout"]),
    )
    tcfg = _make_train_config(task["tcfg_base"], hp, seed, task.get("max_epochs"))
    set_seed(seed)
    model = build_model(mcfg)
    n_params = count_parameters(model)
    t0 = time.time()
    res = train_model(model, ds["train"], ds["val"], tcfg, device=task["device"])
    wall = time.time() - t0

    pred_val = predict_scaled(res.model, ds["val"], device=task["device"])
    val_rmse_check = float(np.sqrt(np.mean((pred_val - ds["val"].y) ** 2)))
    pred_val_raw = t_sc.inverse_transform(pred_val.reshape(-1, 1)).ravel()
    pooled_val = evaluate_returns(
        ds["val"].y_raw, pred_val_raw, ds["val"].ref_close,
        rmse_threshold=float(task["rmse_threshold"]),
    )
    row = {
        "model": model_type, "feature_set": feature_set,
        "seq_len": int(task["seq_len"]), "trial": int(task["trial"]),
        "seed": seed, "n_params": n_params, "n_features": len(cols),
        "hidden_size": int(hp["hidden_size"]), "num_layers": int(hp["num_layers"]),
        "dropout": float(hp["dropout"]), "lr": float(hp["lr"]),
        "weight_decay": float(hp["weight_decay"]), "batch_size": int(hp["batch_size"]),
        "loss": str(hp["loss"]),
        "val_rmse_scaled": float(res.best_val_rmse),
        "val_rmse_scaled_check": val_rmse_check,
        "val_rmse_dollars_pooled": float(pooled_val.rmse_dollars),
        "val_mae_dollars_pooled": float(pooled_val.mae_dollars),
        "val_skill_pooled": float(pooled_val.skill),
        "val_directional_accuracy_pooled": float(pooled_val.directional_accuracy),
        "best_epoch": int(res.best_epoch), "epochs_run": int(res.epochs_run),
        "wall_seconds": round(wall, 2), "n_val": int(len(ds["val"])),
    }
    return row, pd.DataFrame(res.history)


def _append_csv(path: Path, row: dict) -> None:
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def run_random_search(cfg: dict, models: list[str], feature_set: str = "all",
                      n_trials: int | None = None, seq_lens: list[int] | None = None,
                      max_epochs: int | None = None, device: str | None = None,
                      out_dir: str = "artifacts/tuning", jobs: int = 1,
                      threads_per_job: int = 4, verbose: bool = True) -> pd.DataFrame:
    tcfg_base = dict(cfg["training"])
    search = cfg["tuning"]["search_space"]
    losses = list(cfg["tuning"].get("losses", ["mse"]))
    n_trials = int(n_trials or cfg["tuning"]["n_trials"])
    seq_lens = [int(L) for L in (seq_lens or cfg.get("features", {}).get("seq_lens", [10, 20, 60]))]
    base_seed = int(cfg.get("seed", 42))
    dev = device or str(tcfg_base.get("device", "auto"))
    rmse_threshold = float(cfg.get("evaluation", {}).get("rmse_threshold_dollars", 5.0))

    out = resolve_path(out_dir)
    trials_path = out / "trials.csv"
    hist_dir = out / "histories"
    hist_dir.mkdir(parents=True, exist_ok=True)
    if trials_path.exists():
        trials_path.unlink()

    tasks = []
    for L in seq_lens:
        rng = np.random.default_rng(base_seed + 1000 * L)
        sampled = [sample_hyperparams(rng, search, losses) for _ in range(n_trials)]
        for trial in range(n_trials):
            for model_type in models:
                tasks.append({
                    "model_type": model_type, "seq_len": L, "trial": trial,
                    "seed": base_seed + trial, "hp": sampled[trial],
                    "max_epochs": max_epochs, "tcfg_base": tcfg_base,
                    "device": dev, "rmse_threshold": rmse_threshold,
                })

    if verbose:
        print(f"device={resolve_device(dev)} jobs={jobs} threads/job={threads_per_job} "
              f"trials={len(tasks)}", flush=True)

    rows = []
    total = len(tasks)
    if jobs <= 1:
        _init_worker(cfg, feature_set, dev, threads_per_job)
        for i, task in enumerate(tasks, 1):
            row, hist = _run_trial_task(task)
            hist.to_csv(hist_dir / f"{row['model']}_L{row['seq_len']}_trial{row['trial']:02d}.csv",
                        index=False)
            _append_csv(trials_path, row)
            rows.append(row)
            if verbose:
                print(f"[{i}/{total}] {row['model']} L={row['seq_len']} trial={row['trial']} "
                      f"val_rmse_scaled={row['val_rmse_scaled']:.4f} "
                      f"best_epoch={row['best_epoch']} run={row['epochs_run']} "
                      f"{row['wall_seconds']:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=jobs, initializer=_init_worker,
            initargs=(cfg, feature_set, dev, threads_per_job),
        ) as ex:
            futures = {ex.submit(_run_trial_task, t): t for t in tasks}
            for i, fut in enumerate(as_completed(futures), 1):
                row, hist = fut.result()
                hist.to_csv(hist_dir / f"{row['model']}_L{row['seq_len']}_trial{row['trial']:02d}.csv",
                            index=False)
                _append_csv(trials_path, row)
                rows.append(row)
                if verbose:
                    print(f"[{i}/{total}] {row['model']} L={row['seq_len']} trial={row['trial']} "
                          f"val_rmse_scaled={row['val_rmse_scaled']:.4f} "
                          f"best_epoch={row['best_epoch']} run={row['epochs_run']} "
                          f"{row['wall_seconds']:.1f}s", flush=True)

    df = pd.DataFrame(rows).sort_values(["model", "seq_len", "trial"]).reset_index(drop=True)
    df.to_csv(trials_path, index=False)
    return df


def _train_with_fixed(mcfg: ModelConfig, tcfg: TrainConfig, train, val, device: str):
    set_seed(tcfg.seed)
    model = build_model(mcfg)
    return train_model(model, train, val, tcfg, device=device)


def run_ablation_parallel(cfg: dict, chosen: pd.DataFrame, jobs: int = 5,
                          threads_per_job: int = 4, device: str | None = None,
                          verbose: bool = True) -> pd.DataFrame:
    """Feature ablation with the chosen setup per model, seeds 0,1,2, parallel workers."""
    tcfg_base = dict(cfg["training"])
    dev = device or str(tcfg_base.get("device", "auto"))
    rmse_threshold = float(cfg.get("evaluation", {}).get("rmse_threshold_dollars", 5.0))
    tasks = []
    for _, c in chosen.iterrows():
        hp = {
            "hidden_size": int(c["hidden_size"]), "num_layers": int(c["num_layers"]),
            "dropout": float(c["dropout"]), "lr": float(c["lr"]),
            "weight_decay": float(c["weight_decay"]), "batch_size": int(c["batch_size"]),
            "loss": str(c["loss"]),
        }
        for feature_set in FEATURE_GROUPS:
            for seed in [0, 1, 2]:
                tasks.append({
                    "model_type": str(c["model"]), "feature_set": feature_set,
                    "seq_len": int(c["seq_len"]), "trial": -1, "seed": seed, "hp": hp,
                    "tcfg_base": tcfg_base, "device": dev, "rmse_threshold": rmse_threshold,
                    "max_epochs": None,
                })
    rows = []
    total = len(tasks)
    if jobs <= 1:
        _init_worker(cfg, "all", dev, threads_per_job)
        for i, task in enumerate(tasks, 1):
            row, _ = _run_trial_task(task)
            rows.append(row)
            if verbose:
                print(f"ablation [{i}/{total}] {row['model']} L={row['seq_len']} "
                      f"features={row['feature_set']} seed={row['seed']} "
                      f"val_rmse_scaled={row['val_rmse_scaled']:.4f} "
                      f"val_rmse_$={row['val_rmse_dollars_pooled']:.3f} "
                      f"run={row['epochs_run']} {row['wall_seconds']:.0f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker,
                                 initargs=(cfg, "all", dev, threads_per_job)) as ex:
            futures = [ex.submit(_run_trial_task, t) for t in tasks]
            for i, fut in enumerate(as_completed(futures), 1):
                row, _ = fut.result()
                rows.append(row)
                if verbose:
                    print(f"ablation [{i}/{total}] {row['model']} L={row['seq_len']} "
                          f"features={row['feature_set']} seed={row['seed']} "
                          f"val_rmse_scaled={row['val_rmse_scaled']:.4f} "
                          f"val_rmse_$={row['val_rmse_dollars_pooled']:.3f} "
                          f"run={row['epochs_run']} {row['wall_seconds']:.0f}s", flush=True)
    return pd.DataFrame(rows).sort_values(["model", "feature_set", "seed"]).reset_index(drop=True)


def ablation_and_selection(cfg: dict, trials: pd.DataFrame, device: str | None = None,
                           verbose: bool = True, ablation: pd.DataFrame | None = None,
                           jobs: int = 1, threads_per_job: int = 4) -> dict:
    """Pick the best trial per (model, seq_len); run feature ablation; freeze configs."""
    tcfg_base = cfg["training"]
    dev = device or str(tcfg_base.get("device", "auto"))
    seq_lens = [int(L) for L in cfg.get("features", {}).get("seq_lens", [10, 20, 60])]
    out = resolve_path("artifacts/tuning")

    # Best trial per (model, seq_len) on all features.
    best_rows = (
        trials[trials["feature_set"] == "all"]
        .sort_values(["val_rmse_scaled"], kind="mergesort")
        .groupby(["model", "seq_len"], as_index=False).first()
    )
    best_rows.to_csv(out / "best_by_length.csv", index=False)

    # Sequence-length comparison table (validation).
    seq_table = best_rows[[
        "model", "seq_len", "trial", "hidden_size", "num_layers", "dropout", "lr",
        "weight_decay", "batch_size", "loss", "val_rmse_scaled",
        "val_rmse_dollars_pooled", "val_skill_pooled", "n_val",
    ]].sort_values(["model", "seq_len"]).reset_index(drop=True)
    seq_table.to_csv(out / "seq_len_validation.csv", index=False)

    # Chosen setup per model type: lowest validation RMSE over sequence lengths.
    chosen = (
        seq_table.sort_values(["val_rmse_scaled"], kind="mergesort")
        .groupby("model", as_index=False).first()
    )

    if ablation is None:
        ablation = run_ablation_parallel(cfg, chosen, jobs=jobs,
                                         threads_per_job=threads_per_job, device=device,
                                         verbose=verbose)
        ablation = ablation.rename(columns={"val_directional_accuracy_pooled":
                                            "val_directional_accuracy"})
    ablation.to_csv(out / "ablation.csv", index=False)
    summary = (
        ablation.groupby(["model", "seq_len", "feature_set", "n_features"], as_index=False)
        .agg(val_rmse_scaled_mean=("val_rmse_scaled", "mean"),
             val_rmse_scaled_std=("val_rmse_scaled", "std"),
             val_rmse_dollars_mean=("val_rmse_dollars_pooled", "mean"),
             val_skill_mean=("val_skill_pooled", "mean"),
             val_dir_acc_mean=("val_directional_accuracy", "mean"),
             n_seeds=("seed", "count"))
    )
    summary.to_csv(out / "ablation_summary.csv", index=False)

    final_models = {}
    for _, c in chosen.iterrows():
        model_type = str(c["model"])
        final_models[model_type] = {
            "feature_set": "all",
            "seq_len": int(c["seq_len"]),
            "trial": int(c["trial"]),
            "model_config": {
                "model_type": model_type,
                "input_size": int(len(FEATURE_GROUPS["all"])),
                "hidden_size": int(c["hidden_size"]),
                "num_layers": int(c["num_layers"]),
                "dropout": float(c["dropout"]),
            },
            "train_config": {
                "loss": str(c["loss"]),
                "huber_delta": float(tcfg_base.get("huber_delta", 1.0)),
                "lr": float(c["lr"]),
                "weight_decay": float(c["weight_decay"]),
                "batch_size": int(c["batch_size"]),
                "max_epochs": int(tcfg_base["max_epochs"]),
                "patience": int(tcfg_base["patience"]),
                "min_delta": float(tcfg_base.get("min_delta", 0.0)),
                "clip_norm": float(tcfg_base.get("clip_norm", 1.0)),
                "lr_factor": float(tcfg_base.get("lr_factor", 0.5)),
                "lr_patience": int(tcfg_base.get("lr_patience", 5)),
                "min_lr": float(tcfg_base.get("min_lr", 1e-6)),
            },
            "selection": {
                "metric": "validation RMSE of the scaled return",
                "val_rmse_scaled": float(c["val_rmse_scaled"]),
                "val_rmse_dollars_pooled": float(c["val_rmse_dollars_pooled"]),
                "val_skill_pooled": float(c["val_skill_pooled"]),
                "n_val": int(c["n_val"]),
            },
        }

    final_cfg = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tickers": list(cfg["data"]["tickers"]),
        "data_start": str(cfg["data"]["start"]),
        "data_end": str(cfg["data"]["end"]),
        "splits": cfg["splits"],
        "feature_set": "all",
        "feature_cols": list(FEATURE_GROUPS["all"]),
        "seq_lens": seq_lens,
        "n_trials_per_model_and_length": int(cfg["tuning"]["n_trials"]),
        "search_space": cfg["tuning"]["search_space"],
        "losses": cfg["tuning"].get("losses", ["mse"]),
        "retrain_seeds": [int(s) for s in cfg["training"].get("random_seeds", [0, 1, 2, 3, 4])],
        "selected_by": "validation RMSE of scaled return (common validation target dates)",
        "models": final_models,
        "ablation": {
            "summary": summary.to_dict(orient="records"),
            "note": "Chosen setup per model type retrained with seeds 0,1,2 on each feature set; "
                    "same validation target dates.",
        },
    }
    cfg_path = resolve_path("artifacts/configs/final_configs.json")
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(final_cfg, indent=2), encoding="utf-8")
    return final_cfg


def run_tune(cfg: dict, models: list[str] | None = None, feature_set: str = "all",
             n_trials: int | None = None, seq_lens: list[int] | None = None,
             max_epochs: int | None = None, device: str | None = None,
             jobs: int = 1, threads_per_job: int = 4) -> dict:
    trials = run_random_search(cfg, models or ["rnn", "lstm"], feature_set=feature_set,
                               n_trials=n_trials, seq_lens=seq_lens,
                               max_epochs=max_epochs, device=device,
                               jobs=jobs, threads_per_job=threads_per_job)
    if feature_set != "all" or (models and set(models) != {"rnn", "lstm"}):
        print("Selection/ablation need the full 'all' search for both models; skipped.")
        return {}
    return ablation_and_selection(cfg, trials, device=device, jobs=jobs,
                                  threads_per_job=threads_per_job)
