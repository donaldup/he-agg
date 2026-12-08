#!/usr/bin/env python
"""
Runs a full station-count x trial grid for one scheme, IN A SINGLE PROCESS
on whatever machine you run this on.

USE THIS FOR: fast local correctness/sanity testing before deploying to
real hardware, and for quick iteration.

DO NOT USE THIS FOR: the numbers you report in the paper as "RPi 4
encryption overhead" or "Xeon aggregation latency" -- those MUST come from
heagg.network.station_node + heagg.network.aggregation_server run on the
actual two machines (see scripts/run_round_single_pi.py and the README's
"Real hardware measurement" section), because a single process on a
laptop does not reproduce either device's real constraints.

    python scripts/run_local_experiment.py --scheme paillier \
        --model checkpoints/model.pt --windows data/windows.pkl \
        --out results/paillier.csv
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from heagg.crypto.bfv_scheme import BFVScheme
from heagg.crypto.paillier_scheme import PaillierScheme
from heagg.crypto.dp_scheme import SecureAggDPScheme, gaussian_sigma
from heagg.analysis.metrics import CsvLogger, rmse, mae
from heagg.models.tcn_gru import TCNGRUForecaster

STATION_COUNTS = [10, 50, 100, 250, 500]
N_TRIALS = 100
DP_EPSILONS = [0.1, 0.5, 1, 2, 5, 10]


def load_model(path: str, n_features: int) -> TCNGRUForecaster:
    model = TCNGRUForecaster(n_features=n_features)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


def get_station_batch(dataset: dict, model: TCNGRUForecaster, n_stations: int, trial: int):
    """Samples n_stations real test windows and returns (predictions, ground_truth_sum)."""
    rng = np.random.default_rng(trial)
    usable_stations = [sid for sid, d in dataset.items() if len(d["test"][0]) > 0]
    # If n_stations exceeds the number of distinct real stations, stations are
    # re-sampled WITH replacement (different random test windows each time).
    # State this explicitly in the paper's methodology.
    chosen = rng.choice(usable_stations, size=n_stations, replace=(n_stations > len(usable_stations)))

    preds, truths = [], []
    for sid in chosen:
        X_test, y_test = dataset[sid]["test"]
        idx = rng.integers(0, len(X_test))
        with torch.no_grad():
            pred = model(torch.tensor(X_test[idx : idx + 1], dtype=torch.float32)).numpy()[0]
        preds.append(pred)
        truths.append(y_test[idx])

    return preds, np.sum(truths, axis=0)


def run(scheme_name: str, model_path: str, windows_path: str, out_path: str, sensitivity: float | None):
    with open(windows_path, "rb") as f:
        dataset = pickle.load(f)
    n_features = next(iter(dataset.values()))["train"][0].shape[-1]
    model = load_model(model_path, n_features)

    logger = CsvLogger(out_path)

    epsilons = DP_EPSILONS if scheme_name == "dp" else [None]

    for n_stations in STATION_COUNTS:
        for epsilon in epsilons:
            for trial in range(N_TRIALS):
                preds, ground_truth = get_station_batch(dataset, model, n_stations, trial)

                if scheme_name == "bfv":
                    scheme = BFVScheme()
                elif scheme_name == "paillier":
                    scheme = PaillierScheme()
                elif scheme_name == "dp":
                    assert sensitivity is not None, "run scripts/compute_sensitivity.py first"
                    scheme = SecureAggDPScheme(n_stations=n_stations, sensitivity=sensitivity,
                                                epsilon=epsilon, master_seed=trial)
                else:
                    raise ValueError(scheme_name)

                enc_times, payloads = [], []
                for i, p in enumerate(preds):
                    t0 = time.perf_counter()
                    payload = scheme.encrypt(p, i)
                    enc_times.append((time.perf_counter() - t0) * 1000)
                    payloads.append(payload)

                t0 = time.perf_counter()
                agg = scheme.aggregate(payloads)
                agg_time = (time.perf_counter() - t0) * 1000

                t0 = time.perf_counter()
                result = scheme.decrypt(agg)
                dec_time = (time.perf_counter() - t0) * 1000

                logger.log(dict(
                    scheme=scheme_name, n_stations=n_stations, trial_id=trial,
                    epsilon=epsilon if epsilon is not None else "",
                    enc_time_ms=round(float(np.mean(enc_times)), 4),
                    agg_time_ms=round(agg_time, 4), dec_time_ms=round(dec_time, 4),
                    ciphertext_bytes_per_station=scheme.payload_size_bytes(payloads[0]),
                    rmse=round(rmse(ground_truth, result), 6),
                    mae=round(mae(ground_truth, result), 6),
                ))
            print(f"[{scheme_name}] n={n_stations} eps={epsilon} done")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", choices=["bfv", "paillier", "dp"], required=True)
    parser.add_argument("--model", default="checkpoints/model.pt")
    parser.add_argument("--windows", default="data/windows.pkl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sensitivity", type=float, default=None,
                         help="Required for --scheme dp; get this from scripts/compute_sensitivity.py")
    args = parser.parse_args()
    run(args.scheme, args.model, args.windows, args.out, args.sensitivity)


if __name__ == "__main__":
    main()
