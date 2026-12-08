from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from heagg.models.tcn_gru import TCNGRUForecaster


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int = 64, shuffle: bool = True) -> DataLoader:
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)
    return DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=shuffle)


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_features: int,
    horizon: int = 24,
    lr: float = 0.001,
    max_epochs: int = 100,
    patience: int = 10,
    device: str = "cpu",
) -> tuple[TCNGRUForecaster, dict]:
    """Train one station's (or a shared, if you pool data) TCN-GRU model.

    Matches the paper's stated hyperparameters: Adam, lr=0.001, up to 100
    epochs, early stopping on validation loss.
    """
    model = TCNGRUForecaster(n_features=n_features, horizon=horizon).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader = make_loader(X_val, y_val, shuffle=False)

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(max_epochs):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                val_losses.append(loss_fn(pred, yb).item())

        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        val_loss = float(np.mean(val_losses)) if val_losses else float("nan")
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(f"epoch {epoch+1:3d}/{max_epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

        if epochs_without_improvement >= patience:
            print(f"early stopping at epoch {epoch+1} (best val_loss={best_val_loss:.4f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def quantize_int16(model: TCNGRUForecaster) -> dict:
    """Quantize weights to 16-bit integers for edge inference, matching the
    paper's claim of int16-quantized deployment on the RPi 4. This returns
    a plain dict of quantized tensors + scale factors; wire this into your
    actual edge-inference runtime (TFLite, ONNX Runtime Mobile, etc.) as
    needed -- this function only produces the quantized representation.
    """
    quantized = {}
    for name, param in model.state_dict().items():
        scale = param.abs().max() / 32767.0 if param.numel() > 0 else 1.0
        scale = scale if scale > 0 else 1.0
        q = torch.clamp((param / scale).round(), -32768, 32767).to(torch.int16)
        quantized[name] = {"data": q, "scale": float(scale)}
    return quantized
