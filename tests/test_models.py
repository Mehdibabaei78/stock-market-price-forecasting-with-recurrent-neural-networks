"""Offline tests for RNN/LSTM models, training loop and checkpoint reload."""
import numpy as np
import pytest
import torch

from src.features.sequences import SplitData
from src.models.recurrent import ModelConfig, build_model, count_parameters
from src.train.checkpoint import load_checkpoint, save_checkpoint
from src.train.trainer import TrainConfig, predict_scaled, train_model


def test_forward_shapes_for_both_models():
    for cell in ("rnn", "lstm"):
        cfg = ModelConfig(model_type=cell, input_size=7, hidden_size=16, num_layers=2, dropout=0.2)
        model = build_model(cfg)
        x = torch.randn(5, 10, 7)
        out = model(x)
        assert out.shape == (5,)
        assert count_parameters(model) > 0


def test_lstm_has_more_parameters_than_rnn():
    rnn = count_parameters(build_model(ModelConfig(model_type="rnn", hidden_size=32)))
    lstm = count_parameters(build_model(ModelConfig(model_type="lstm", hidden_size=32)))
    assert lstm > rnn


def tiny_data(n=24, seq_len=6, f=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, seq_len, f)).astype(np.float32)
    # Learnable target: depends on the last step, so a tiny batch can be memorised.
    y_true = (0.8 * X[:, -1, 0] - 0.5 * X[:, -1, 1]).astype(np.float64)
    return SplitData(
        X=X, y=y_true.astype(np.float32), y_raw=y_true,
        target_date=np.arange(n).astype("datetime64[D]"),
        ref_close=np.full(n, 100.0), ticker=np.array(["A"] * n, dtype=object),
        feature_cols=[f"f{i}" for i in range(f)],
    )


@pytest.mark.parametrize("cell", ["rnn", "lstm"])
def test_both_models_overfit_tiny_batch(cell):
    data = tiny_data(n=16, seq_len=5, f=3, seed=1)
    cfg = ModelConfig(model_type=cell, input_size=3, hidden_size=24, num_layers=1, dropout=0.0)
    tcfg = TrainConfig(lr=1e-2, batch_size=16, max_epochs=300, patience=300, clip_norm=1.0, seed=0)
    result = train_model(build_model(cfg), data, None, tcfg, device="cpu")
    initial = result.history[0]["train_loss"]
    final = result.history[-1]["train_loss"]
    assert final < 0.05 * initial
    assert final < 1e-3
    # Prediction after restore matches the memorised target.
    pred = predict_scaled(result.model, data, device="cpu")
    assert np.sqrt(np.mean((pred - data.y) ** 2)) < 0.05


def test_early_stopping_restores_best_epoch():
    train, val = tiny_data(n=32, seed=2), tiny_data(n=16, seed=3)
    cfg = ModelConfig(model_type="lstm", input_size=3, hidden_size=8, dropout=0.3)
    tcfg = TrainConfig(lr=5e-3, batch_size=32, max_epochs=150, patience=5, seed=0)
    res = train_model(build_model(cfg), train, val, tcfg, device="cpu")
    assert res.best_epoch >= 1
    assert res.epochs_run <= 150
    # Best epoch is where the minimum validation RMSE occurred.
    rmses = [h["val_rmse_scaled"] for h in res.history]
    assert min(rmses) == pytest.approx(res.best_val_rmse)
    assert res.history[res.best_epoch - 1]["val_rmse_scaled"] == pytest.approx(min(rmses))


def test_checkpoint_reload_gives_same_predictions(tmp_path):
    data = tiny_data(n=12, seed=4)
    cfg = ModelConfig(model_type="lstm", input_size=3, hidden_size=16, num_layers=2, dropout=0.2)
    model = build_model(cfg)
    tcfg = TrainConfig(lr=1e-3, batch_size=4, max_epochs=2, patience=10, seed=0)
    res = train_model(model, data, data, tcfg, device="cpu")
    pred_before = predict_scaled(res.model, data, device="cpu")
    path = save_checkpoint(tmp_path / "m.pt", res.model, meta={"seed": 0}, history=res.history)

    loaded, payload = load_checkpoint(path)
    assert payload["meta"]["seed"] == 0
    assert loaded.cfg.to_dict() == cfg.to_dict()
    pred_after = predict_scaled(loaded, data, device="cpu")
    np.testing.assert_allclose(pred_before, pred_after, rtol=0, atol=1e-6)
    # A fresh, untrained model with the same config gives different predictions.
    assert not np.allclose(predict_scaled(build_model(cfg), data, device="cpu"), pred_before)


def test_reproducible_with_same_seed():
    data = tiny_data(n=20, seed=5)
    outs = []
    for _ in range(2):
        cfg = ModelConfig(model_type="rnn", input_size=3, hidden_size=8, dropout=0.1)
        tcfg = TrainConfig(lr=1e-3, batch_size=8, max_epochs=3, seed=7)
        # Seed before model creation (as the training pipeline does).
        torch.manual_seed(tcfg.seed)
        res = train_model(build_model(cfg), data, data, tcfg, device="cpu")
        outs.append(predict_scaled(res.model, data, device="cpu"))
    np.testing.assert_allclose(outs[0], outs[1], rtol=0, atol=1e-6)
