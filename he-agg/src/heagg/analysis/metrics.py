from __future__ import annotations

import csv
import os

import numpy as np

FIELDS = [
    "scheme", "n_stations", "trial_id", "epsilon",
    "enc_time_ms", "agg_time_ms", "dec_time_ms",
    "ciphertext_bytes_per_station", "rmse", "mae",
]


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))


class CsvLogger:
    """Appends rows to a CSV, creating it with a header if it doesn't exist.

    Safe to call from multiple short-lived processes (e.g. one server
    invocation per trial) since it opens in append mode each time rather
    than holding the file open across the whole experiment.
    """

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    def log(self, row: dict):
        full_row = {k: row.get(k, "") for k in FIELDS}
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(full_row)
