"""Configuration loading and CLI override helpers."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Load a YAML config. Relative paths are resolved from the project root."""
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {p} is empty or not a mapping")
    return cfg


def apply_overrides(cfg: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of cfg with non-None overrides applied.

    ``tickers`` is split into a list if given as a comma-separated string.
    """
    out = copy.deepcopy(cfg)
    for key, value in overrides.items():
        if value is None:
            continue
        if key == "tickers" and isinstance(value, str):
            value = [t.strip().upper() for t in value.split(",") if t.strip()]
        if key in ("start", "end"):
            out.setdefault("data", {})[key] = value
        else:
            out[key] = value
    return out


def resolve_path(path: str | Path) -> Path:
    """Resolve a possibly relative path against the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p
