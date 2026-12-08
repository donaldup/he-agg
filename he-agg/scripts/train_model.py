#!/usr/bin/env python
"""
Step 3. Trains the TCN-GRU model (pooled across all stations, which is a
reasonable default for shared-model deployment; swap in a per-station
loop if your paper describes per-station models specifically) and prints
the plaintext RMSE/MAE -- this is your real Table I "Plaintext Baseline"
row. Compare it to what the current paper draft claims (2.847 / 1.923 kWh)
and update the paper with whatever you actually get here.

    python scripts/train_model.py --windows data/windows.pkl --out checkpoints/model.pt
"""
import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from heagg.models.train import train_model
from heagg.analysis.metrics import rmse, mae


def pool_splits(dataset: dict, split: str):
    Xs, ys = [], []
    for station_data in dataset.values():
        X, y = station_data[split]
        if len(X) > 0:
            Xs.append(X)
            ys.append(y)
    return np.concatenate(Xs), np.concatenate(ys)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", default="data/windows.pkl")
    parser.add_argument("--out", default="checkpoints/model.pt")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    with open(args.windows, "rb") as f:
        dataset = pickle.load(f)

    X_train, y_train = pool_splits(dataset, "train")
    X_val, y_val = pool_splits(dataset, "val")
    X_test, y_test = pool_splits(dataset, "test")
    print(f"train={X_train.shape} val={X_val.shape} test={X_test.shape}")

    n_features = X_train.shape[-1]
    model, history = train_model(X_train, y_train, X_val, y_val, n_features=n_features,
                                  max_epochs=args.epochs)

    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_test, dtype=torch.float32)).numpy()

    r, m = rmse(y_test, preds), mae(y_test, preds)
    print(f"\nREAL plaintext baseline on held-out test set: RMSE={r:.4f} kWh  MAE={m:.4f} kWh")
    print("Update Table I in the paper with these numbers (not the placeholders).")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print(f"Saved model to {args.out}")


if __name__ == "__main__":
    main()
