"""Test-set evaluation, comparison tables and volatility analysis (T6).

Everything is computed from saved checkpoints and frozen configs:
- per-ticker, per-model metrics on test (mean and std over the 5 seeds)
- naive and Ridge baselines on the same test target dates
- volatility regimes (terciles from train) and a stress test on input returns
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.metrics import evaluate_returns
from src.features.indicators import FEATURE_GROUPS, compute_features
from src.features.prepare import load_processed_features
from src.features.sequences import (
    SplitData, build_datasets, common_target_dates, load_scalers, make_sequences,
    restrict_to_dates,
)
from src.models.baselines import RidgeBaseline, predict_naive
from src.models.recurrent import ModelConfig, build_model
from src.train.checkpoint import load_checkpoint
from src.train.final_train import load_final_configs, model_dir
from src.train.trainer import resolve_device, predict_scaled
from src.utils.config import resolve_path

METRIC_COLS = ["n", "mae_dollars", "rmse_dollars", "mean_close", "rmse_pct_mean_close",
               "naive_rmse_dollars", "skill", "directional_accuracy", "always_up_rate",
               "rmse_under_5", "rmse_threshold"]


def load_eval_datasets(cfg: dict) -> tuple[dict[int, dict[str, SplitData]], dict[str, SplitData], dict]:
    """Datasets for every frozen length, val/test restricted to common target dates."""
    final = load_final_configs()
    feature_set = final["feature_set"]
    seq_lens = [int(L) for L in final["seq_lens"]]
    feats = load_processed_features(cfg)
    f_sc, t_sc, cols = load_scalers(resolve_path(f"artifacts/scalers/{feature_set}"))
    assert cols == list(final["feature_cols"])
    by_len = {L: build_datasets(feats, cols, L, cfg["splits"], f_sc, t_sc) for L in seq_lens}
    common = common_target_dates(by_len)
    for L in seq_lens:
        for split in ("val", "test"):
            by_len[L][split] = restrict_to_dates(by_len[L][split], common[split])
    return by_len, {"scaler": (f_sc, t_sc, cols), "final": final, "common": common}, feats


def model_predictions_test(by_len: dict, final: dict, device: str = "auto") -> dict:
    """Predict raw log returns on test for every model and seed.

    Returns {(model, seed): {"pred": array, "data": SplitData}}.
    """
    out = {}
    for model_type, spec in final["models"].items():
        L = int(spec["seq_len"])
        data = by_len[L]["test"]
        d = model_dir(model_type, L)
        for seed in final["retrain_seeds"]:
            path = d / f"seed{int(seed)}.pt"
            model, payload = load_checkpoint(path)
            meta = payload["meta"]
            assert int(meta["seq_len"]) == L
            pred_scaled = predict_scaled(model, data, device=device)
            t_sc = load_scalers(resolve_path(meta["scaler_dir"]))[1]
            pred_raw = t_sc.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
            out[(model_type, int(seed))] = {"pred": pred_raw, "data": data}
    return out


def compute_test_metrics(cfg: dict, by_len: dict, info: dict, device: str = "auto") -> pd.DataFrame:
    final, (f_sc, t_sc, cols) = info["final"], info["scaler"]
    rmse_threshold = float(cfg.get("evaluation", {}).get("rmse_threshold_dollars", 5.0))
    preds = model_predictions_test(by_len, final, device=device)

    # All NN model seeds must be aligned on test target dates.
    first = next(iter(preds.values()))["data"]
    # Ridge uses the same windows as the first frozen model (same test dates).
    ridge_L = int(next(iter(final["models"].values()))["seq_len"])

    rows = []
    tickers = sorted(set(first.ticker))

    def add(model_name: str, seed: int, data: SplitData, pred: np.ndarray):
        for t in tickers:
            m = data.ticker == t
            met = evaluate_returns(data.y_raw[m], pred[m], data.ref_close[m], rmse_threshold)
            rows.append({"model": model_name, "seed": seed, "ticker": t, **met.as_dict()})

    add("naive", -1, first, predict_naive(first))

    train = by_len[ridge_L]["train"]
    ridge = RidgeBaseline(
        alpha=float(cfg.get("baselines", {}).get("ridge_alpha", 1.0)), target_scaler=t_sc
    ).fit(train)
    add("ridge", -1, first, ridge.predict_returns(first))

    for (model_name, seed), p in preds.items():
        data = p["data"]
        assert np.array_equal(data.target_date, first.target_date)
        assert np.array_equal(data.ticker, first.ticker)
        add(model_name, seed, data, p["pred"])

    return pd.DataFrame(rows)


def aggregate_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Mean / std over seeds per (model, ticker)."""
    metric = ["mae_dollars", "rmse_dollars", "rmse_pct_mean_close", "skill",
              "directional_accuracy", "always_up_rate", "naive_rmse_dollars"]
    agg = (
        df.groupby(["model", "ticker"], as_index=False)
        .agg(n=("n", "first"),
             mean_close=("mean_close", "first"),
             n_seeds=("seed", lambda s: int((s >= 0).sum())),
             seeds_rmse_under_5=("rmse_under_5", "sum"))
    )
    for c in metric:
        agg[f"{c}_mean"] = df.groupby(["model", "ticker"])[c].mean().to_numpy()
        agg[f"{c}_std"] = df.groupby(["model", "ticker"])[c].std(ddof=1).fillna(0.0).to_numpy()
    agg["rmse_under_5"] = agg["rmse_dollars_mean"] < 5.0
    return agg


def render_comparison_md(agg: pd.DataFrame) -> str:
    lines = [
        "# Test comparison table (T6)",
        "",
        "Target dates in the test split (2024-2025), common to all sequence lengths "
        "(L = 10, 20, 60). Predicted price = close_t * exp(r_hat). Dollar errors are in USD. "
        "Skill = 1 - RMSE / naive RMSE (> 0 beats naive). Directional accuracy is shown "
        "beside the always-up rate on the same days. Neural models: mean over 5 seeds "
        "(+- std of RMSE); baselines are deterministic (seed -1). "
        "Acceptance rule: RMSE < $5 (PASS/FAIL on the mean RMSE).",
        "",
        "| Model | Ticker | N | MAE $ | RMSE $ | RMSE % mean close | Skill | Dir acc | Always-up | RMSE < $5 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    order = {"naive": 0, "ridge": 1, "rnn": 2, "lstm": 3}
    for _, r in agg.sort_values(["ticker", "model"], key=lambda s: s.map(
            lambda v: f"{order.get(v, 9)}" if s.name == "model" else v)).iterrows():
        has_std = r["n_seeds"] > 0 and r["model"] in ("rnn", "lstm")
        rmse_txt = (f"{r['rmse_dollars_mean']:.3f} +- {r['rmse_dollars_std']:.3f}"
                    if has_std else f"{r['rmse_dollars_mean']:.3f}")
        mae_txt = (f"{r['mae_dollars_mean']:.3f} +- {r['mae_dollars_std']:.3f}"
                   if has_std else f"{r['mae_dollars_mean']:.3f}")
        skill_txt = (f"{r['skill_mean']:+.4f} +- {r['skill_std']:.4f}"
                     if has_std else f"{r['skill_mean']:+.4f}")
        dir_txt = (f"{r['directional_accuracy_mean']:.3f} +- {r['directional_accuracy_std']:.3f}"
                   if has_std else f"{r['directional_accuracy_mean']:.3f}")
        pass_txt = "PASS" if r["rmse_under_5"] else "FAIL"
        if r["model"] in ("rnn", "lstm"):
            pass_txt += f" ({int(r['seeds_rmse_under_5'])}/{int(r['n_seeds'])} seeds)"
        lines.append(
            f"| {r['model']} | {r['ticker']} | {int(r['n'])} | {mae_txt} | {rmse_txt} | "
            f"{r['rmse_pct_mean_close_mean']:.2f}% | {skill_txt} | {dir_txt} | "
            f"{r['always_up_rate_mean']:.3f} | {pass_txt} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_tuning_summary_md(cfg: dict) -> str:
    final = load_final_configs()
    out = resolve_path("artifacts/tuning")
    lines = [
        "# Tuning summary (T5)",
        "",
        f"Random search: {final['n_trials_per_model_and_length']} trials per model type and "
        f"sequence length, identical search space for RNN and LSTM, paired hyperparameter "
        f"samples across model types (same sample for a given length and trial index). "
        f"Selection: {final['selected_by']}. Trials: `artifacts/tuning/trials.csv`; "
        f"learning curves: `artifacts/tuning/histories/`.",
        "",
        "## Sequence-length comparison on validation (best trial per model and length)",
        "",
        "| Model | L | Trial | Hidden | Layers | Dropout | LR | Weight decay | Batch | Loss | Val RMSE (scaled) | Val RMSE $ | Val skill |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    if (out / "seq_len_validation.csv").exists():
        t = pd.read_csv(out / "seq_len_validation.csv")
        for _, r in t.iterrows():
            lines.append(
                f"| {r['model']} | {int(r['seq_len'])} | {int(r['trial'])} | "
                f"{int(r['hidden_size'])} | {int(r['num_layers'])} | {r['dropout']} | "
                f"{r['lr']:.2e} | {r['weight_decay']:g} | {int(r['batch_size'])} | {r['loss']} | "
                f"{r['val_rmse_scaled']:.4f} | {r['val_rmse_dollars_pooled']:.3f} | "
                f"{r['val_skill_pooled']:+.4f} |"
            )
    lines += [
        "",
        "## Feature ablation on validation (chosen setup per model, seeds 0,1,2)",
        "",
        "| Model | L | Features | Count | Val RMSE (scaled) mean +- std | Val RMSE $ mean | Val skill | Dir acc |",
        "| --- | ---: | --- | ---: | --- | ---: | ---: | ---: |",
    ]
    if (out / "ablation_summary.csv").exists():
        a = pd.read_csv(out / "ablation_summary.csv")
        for _, r in a.iterrows():
            lines.append(
                f"| {r['model']} | {int(r['seq_len'])} | {r['feature_set']} | "
                f"{int(r['n_features'])} | {r['val_rmse_scaled_mean']:.4f} +- "
                f"{r['val_rmse_scaled_std']:.4f} | {r['val_rmse_dollars_mean']:.3f} | "
                f"{r['val_skill_mean']:+.4f} | {r['val_dir_acc_mean']:.3f} |"
            )
    lines += ["", "## Frozen final setups", ""]
    for m, spec in final["models"].items():
        mc, tc = spec["model_config"], spec["train_config"]
        lines.append(
            f"- **{m.upper()}**: seq_len {spec['seq_len']}, hidden {mc['hidden_size']}, layers "
            f"{mc['num_layers']}, dropout {mc['dropout']}, lr {tc['lr']:.3e}, weight decay "
            f"{tc['weight_decay']:g}, batch {tc['batch_size']}, loss {tc['loss']}, "
            f"val RMSE (scaled) {spec['selection']['val_rmse_scaled']:.4f}."
        )
    lines.append("")
    return "\n".join(lines)
