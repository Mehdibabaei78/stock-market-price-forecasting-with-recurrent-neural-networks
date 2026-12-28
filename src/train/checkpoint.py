"""Checkpoint save/load: weights plus the model config needed to rebuild it."""
from __future__ import annotations

from pathlib import Path

import torch

from src.models.recurrent import ModelConfig, build_model


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    meta: dict | None = None,
    history: list[dict] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_config": model.cfg.to_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": meta or {},
        "history": history or [],
    }
    torch.save(payload, path)
    return path


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> tuple[torch.nn.Module, dict]:
    """Rebuild the model from its checkpoint and load the weights (eval mode)."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    cfg = ModelConfig(**payload["model_config"])
    model = build_model(cfg)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload
