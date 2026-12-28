"""Training loop with early stopping, LR reduction on plateau and gradient clipping."""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.features.sequences import SplitData
from src.utils.seed import set_seed


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@dataclass
class TrainConfig:
    loss: str = "mse"                # "mse" | "huber"
    huber_delta: float = 1.0
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 10               # early stopping patience (epochs)
    min_delta: float = 0.0
    clip_norm: float = 1.0
    lr_factor: float = 0.5           # ReduceLROnPlateau factor
    lr_patience: int = 5
    min_lr: float = 1e-6
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainResult:
    model: nn.Module
    history: list[dict] = field(default_factory=list)
    best_epoch: int = 0
    best_val_rmse: float = float("nan")  # RMSE of the scaled return
    best_val_loss: float = float("nan")
    epochs_run: int = 0


def _loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool,
            seed: int = 0, num_workers: int = 0) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float())
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g,
                      num_workers=num_workers, drop_last=False)


def make_loss(cfg: TrainConfig) -> nn.Module:
    if cfg.loss == "mse":
        return nn.MSELoss()
    if cfg.loss == "huber":
        return nn.HuberLoss(delta=cfg.huber_delta)
    raise ValueError(f"Unknown loss '{cfg.loss}'")


@torch.no_grad()
def predict_scaled(model: nn.Module, data: SplitData, batch_size: int = 2048,
                   device: str = "auto", num_workers: int = 0) -> np.ndarray:
    """Predict scaled returns for a SplitData without shuffling."""
    dev = resolve_device(device)
    model = model.to(dev)
    was_training = model.training
    model.eval()
    preds = []
    loader = _loader(data.X, data.y, batch_size, False, num_workers=num_workers)
    for xb, _ in loader:
        xb = xb.to(dev)
        out = model(xb)
        preds.append(out.detach().cpu().numpy().reshape(-1))
    model.train(was_training)
    return np.concatenate(preds) if preds else np.empty(0, dtype=np.float32)


@torch.no_grad()
def _eval_loss(model: nn.Module, loader: DataLoader, criterion: nn.Module,
               dev: torch.device) -> tuple[float, float]:
    """Return (mean loss, RMSE of scaled return) on a loader."""
    model.eval()
    total_loss, sq_err, n = 0.0, 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(dev), yb.to(dev)
        out = model(xb)
        total_loss += float(criterion(out, yb).item()) * len(yb)
        sq_err += float(((out - yb) ** 2).sum().item())
        n += len(yb)
    model.train()
    return total_loss / max(n, 1), math.sqrt(sq_err / max(n, 1))


def train_model(
    model: nn.Module,
    train: SplitData,
    val: SplitData | None,
    cfg: TrainConfig,
    device: str = "auto",
    num_workers: int = 0,
    verbose: bool = False,
) -> TrainResult:
    """Train with Adam, gradient clipping, early stopping and LR reduction.

    Selection metric: validation RMSE of the scaled return.
    Restores the best validation weights at the end.
    """
    set_seed(cfg.seed)
    dev = resolve_device(device)
    model = model.to(dev)
    criterion = make_loss(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=cfg.lr_factor, patience=cfg.lr_patience, min_lr=cfg.min_lr
        )
        if val is not None else None
    )

    train_loader = _loader(train.X, train.y, cfg.batch_size, True, seed=cfg.seed,
                           num_workers=num_workers)
    val_loader = (_loader(val.X, val.y, max(cfg.batch_size, 512), False, num_workers=num_workers)
                  if val is not None else None)

    history: list[dict] = []
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_val_loss = float("nan")
    wait = 0
    epochs_run = 0

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        running, n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(dev), yb.to(dev)
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            if cfg.clip_norm and cfg.clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
            optimizer.step()
            running += float(loss.item()) * len(yb)
            n += len(yb)
        train_loss = running / max(n, 1)

        if val_loader is not None:
            val_loss, val_rmse = _eval_loss(model, val_loader, criterion, dev)
        else:
            # No validation split (tiny-batch overfit test): monitor train RMSE.
            val_loss, val_rmse = _eval_loss(model, train_loader, criterion, dev)

        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "val_rmse_scaled": val_rmse, "lr": optimizer.param_groups[0]["lr"],
        })
        epochs_run = epoch
        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(f"epoch {epoch:3d} train_loss {train_loss:.5f} val_loss {val_loss:.5f} "
                  f"val_rmse {val_rmse:.5f}")

        if val_rmse < best_val - cfg.min_delta:
            best_val, best_val_loss, best_epoch = val_rmse, val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break

        if scheduler is not None:
            scheduler.step(val_loss)

    model.load_state_dict(best_state)
    model.eval()
    return TrainResult(model=model, history=history, best_epoch=best_epoch,
                       best_val_rmse=best_val, best_val_loss=best_val_loss,
                       epochs_run=epochs_run)
