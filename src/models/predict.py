"""Next-day prediction with the saved models (T7)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.features.prepare import load_processed_features
from src.features.sequences import load_scalers
from src.train.checkpoint import load_checkpoint
from src.train.final_train import load_final_configs, model_dir
from src.train.trainer import resolve_device
from src.utils.config import resolve_path


def predict_next_day(cfg: dict, models: list[str] | None = None,
                     device: str = "auto") -> pd.DataFrame:
    """Forecast the next trading day close for every configured ticker.

    Uses the latest cached trading day in the feature file as day t.
    The predicted return is the mean of the saved seeds; predicted price = close_t * exp(r_hat).
    """
    final = load_final_configs()
    feats = load_processed_features(cfg)
    dev = resolve_device(device)
    rows = []
    for model_type in (models or list(final["models"])):
        spec = final["models"][model_type]
        L = int(spec["seq_len"])
        feature_set = spec["feature_set"]
        f_sc, t_sc, cols = load_scalers(resolve_path(f"artifacts/scalers/{feature_set}"))
        assert cols == list(final["feature_cols"])
        checkpoint_dir = model_dir(model_type, L)
        nets = []
        for seed in final["retrain_seeds"]:
            model, _ = load_checkpoint(checkpoint_dir / f"seed{int(seed)}.pt")
            nets.append(model.to(dev).eval())
        for ticker, df in feats.items():
            d = df[df[cols].notna().all(axis=1)].sort_values("date").reset_index(drop=True)
            if len(d) < L:
                continue
            window = d[cols].iloc[-L:].to_numpy(dtype=np.float64)
            x = torch.from_numpy(f_sc.transform(window).astype(np.float32)).unsqueeze(0).to(dev)
            with torch.no_grad():
                preds_scaled = np.array([float(m(x).cpu().numpy().reshape(-1)[0]) for m in nets])
            r_hat = t_sc.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
            r_mean = float(r_hat.mean())
            last_close = float(d["close"].iloc[-1])
            rows.append({
                "ticker": ticker, "model": model_type, "seq_len": L,
                "as_of_date": pd.Timestamp(d["date"].iloc[-1]).strftime("%Y-%m-%d"),
                "last_close_usd": last_close,
                "predicted_return_pct": 100.0 * (np.exp(r_mean) - 1.0),
                "predicted_return_seed_std_pct": float(100.0 * np.std(np.exp(r_hat) - 1.0, ddof=1))
                if len(r_hat) > 1 else 0.0,
                "predicted_next_close_usd": last_close * float(np.exp(r_mean)),
                "source_data_end": str(cfg["data"]["end"]),
            })
    out = pd.DataFrame(rows).sort_values(["model", "ticker"]).reset_index(drop=True)
    return out
