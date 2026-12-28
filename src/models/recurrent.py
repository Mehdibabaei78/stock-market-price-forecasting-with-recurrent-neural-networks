"""Vanilla RNN and LSTM forecasters (SPEC section 6).

One pooled model per type across all tickers: input (batch, seq_len, features),
recurrent layers, dropout before a linear output of size 1 (next-day log return,
standardised scale). Hidden state of the last time step feeds the head.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn


@dataclass
class ModelConfig:
    model_type: str = "lstm"       # "rnn" | "lstm"
    input_size: int = 13
    hidden_size: int = 64
    num_layers: int = 1
    dropout: float = 0.2           # dropout before the output layer

    def to_dict(self) -> dict:
        return asdict(self)


class RecurrentForecaster(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.model_type not in ("rnn", "lstm"):
            raise ValueError(f"Unknown model_type '{cfg.model_type}'")
        self.cfg = cfg
        cls = nn.RNN if cfg.model_type == "rnn" else nn.LSTM
        # PyTorch dropout acts between recurrent layers (only when num_layers > 1).
        self.rnn = cls(
            input_size=cfg.input_size,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        last = out[:, -1, :]
        return self.head(self.drop(last)).squeeze(-1)


def build_model(cfg: ModelConfig) -> RecurrentForecaster:
    return RecurrentForecaster(cfg)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
