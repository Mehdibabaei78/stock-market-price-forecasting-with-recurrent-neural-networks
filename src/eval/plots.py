"""Plots: actual vs predicted price, residuals, learning curves (T6)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.models.baselines import predict_naive  # noqa: E402
from src.train.final_train import load_final_configs, model_dir  # noqa: E402
from src.utils.config import resolve_path  # noqa: E402


def figures_dir() -> Path:
    d = resolve_path("reports/figures")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _mean_pred(preds: dict, model_type: str) -> np.ndarray:
    vals = [p["pred"] for (m, _), p in preds.items() if m == model_type]
    return np.mean(vals, axis=0)


def plot_price_and_residuals(preds: dict) -> list[Path]:
    """One price plot and one residual plot per ticker (seed-mean predictions)."""
    data = next(iter(preds.values()))["data"]
    naive = predict_naive(data)
    actual = data.ref_close * np.exp(data.y_raw)
    models = sorted({m for (m, _) in preds})
    written = []
    out = figures_dir()
    for ticker in sorted(set(data.ticker)):
        m = data.ticker == ticker
        dates = pd.to_datetime(data.target_date[m])
        order = np.argsort(dates)
        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(dates[order], actual[m][order], label="Actual close", color="black", lw=1.4)
        ax.plot(dates[order], data.ref_close[m][order], label="Naive (close_t)",
                color="grey", lw=1.0, ls="--")
        colors = {"rnn": "tab:blue", "lstm": "tab:orange"}
        for mt in models:
            p = _mean_pred(preds, mt)
            ax.plot(dates[order], (data.ref_close * np.exp(p))[m][order],
                    label=f"{mt.upper()} (mean of seeds)", color=colors.get(mt), lw=1.0)
        ax.set_title(f"{ticker}: actual vs predicted next-day close (test, 2024-2025)")
        ax.set_ylabel("USD")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = out / f"{ticker}_price.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path)

        fig, ax = plt.subplots(figsize=(11, 4))
        for mt in models:
            p = _mean_pred(preds, mt)
            resid = (actual - data.ref_close * np.exp(p))[m][order]
            ax.plot(dates[order], resid, label=f"{mt.upper()} residual", lw=0.8,
                    color=colors.get(mt))
        naive_resid = (actual - data.ref_close)[m][order]
        ax.plot(dates[order], naive_resid, label="Naive residual", lw=0.8, color="grey", alpha=0.7)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{ticker}: residuals (actual - predicted price), test")
        ax.set_ylabel("USD")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = out / f"{ticker}_residuals.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path)
    return written


def plot_learning_curves() -> list[Path]:
    final = load_final_configs()
    out = figures_dir()
    written = []
    for model_type, spec in final["models"].items():
        d = model_dir(model_type, int(spec["seq_len"]))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for seed in final["retrain_seeds"]:
            p = d / f"history_seed{int(seed)}.csv"
            if not p.exists():
                continue
            h = pd.read_csv(p)
            ax.plot(h["epoch"], h["val_rmse_scaled"], label=f"seed {int(seed)}", lw=1.0)
        ax.set_title(f"{model_type.upper()} learning curves (validation RMSE, scaled return)")
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation RMSE (scaled)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = out / f"learning_curves_{model_type}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path)

        # Best-epoch training/validation loss curve for seed 0 for reference.
        p = d / f"history_seed{int(final['retrain_seeds'][0])}.csv"
        if p.exists():
            h = pd.read_csv(p)
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(h["epoch"], h["train_loss"], label="train loss")
            ax.plot(h["epoch"], h["val_loss"], label="val loss")
            best = int(spec["selection"].get("best_epoch", 0))
            ax.set_title(f"{model_type.upper()} loss curves, seed {int(final['retrain_seeds'][0])}")
            ax.set_xlabel("epoch")
            ax.set_ylabel("loss (scaled return)")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
            fig.tight_layout()
            path = out / f"loss_curves_{model_type}.png"
            fig.savefig(path, dpi=120)
            plt.close(fig)
            written.append(path)
    return written
