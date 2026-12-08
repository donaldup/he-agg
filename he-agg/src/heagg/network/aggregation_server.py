"""
Runs on the aggregation server (Intel Xeon). Listens for n_stations
connections, aggregates their payloads, decrypts the result, and logs one
CSV row via heagg.analysis.metrics.

Usage:
    python -m heagg.network.aggregation_server --scheme bfv \
        --n-stations 10 --trial-id 0 --port 9000 \
        --out results/bfv_heagg.csv
"""
from __future__ import annotations

import argparse
import pickle
import socket
import time

import numpy as np

from heagg.crypto.bfv_scheme import BFVScheme
from heagg.crypto.paillier_scheme import PaillierScheme
from heagg.crypto.dp_scheme import SecureAggDPScheme
from heagg.analysis.metrics import CsvLogger, rmse, mae


def build_scheme(scheme_name: str, n_stations: int, scheme_kwargs: dict):
    if scheme_name == "bfv":
        return BFVScheme(**scheme_kwargs)
    if scheme_name == "paillier":
        return PaillierScheme(**scheme_kwargs)
    if scheme_name == "dp":
        return SecureAggDPScheme(n_stations=n_stations, **scheme_kwargs)
    raise ValueError(f"Unknown scheme: {scheme_name}")


def receive_all(conn: socket.socket) -> bytes:
    size = int.from_bytes(conn.recv(8), "big")
    data = b""
    while len(data) < size:
        chunk = conn.recv(min(65536, size - len(data)))
        if not chunk:
            raise ConnectionError("Connection closed before full payload received")
        data += chunk
    return data


def run_server(
    scheme_name: str,
    n_stations: int,
    trial_id: int,
    port: int,
    ground_truth: np.ndarray,
    logger: CsvLogger,
    scheme_kwargs: dict | None = None,
    epsilon: float | None = None,
) -> dict:
    scheme_kwargs = scheme_kwargs or {}
    scheme = build_scheme(scheme_name, n_stations, scheme_kwargs)

    # For BFV/Paillier: the server needs the shared public context/key,
    # which should be distributed out-of-band (file/config) in a real
    # deployment so the server never touches the secret key. This
    # reference implementation instantiates it here for simplicity --
    # replace with a real key-distribution step before field deployment.

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(n_stations)
    print(f"[server] listening on :{port} for {n_stations} stations ({scheme_name})")

    payloads = [None] * n_stations
    for _ in range(n_stations):
        conn, addr = srv.accept()
        data = receive_all(conn)
        msg = pickle.loads(data)
        payloads[msg["station_idx"]] = msg["payload"]
        conn.close()
    srv.close()

    t0 = time.perf_counter()
    agg_payload = scheme.aggregate(payloads)
    agg_time_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    decrypted = scheme.decrypt(agg_payload)
    dec_time_ms = (time.perf_counter() - t0) * 1000

    payload_bytes_per_station = scheme.payload_size_bytes(payloads[0])

    r = rmse(ground_truth, decrypted)
    m = mae(ground_truth, decrypted)

    row = dict(
        scheme=scheme_name,
        n_stations=n_stations,
        trial_id=trial_id,
        epsilon=epsilon if epsilon is not None else "",
        enc_time_ms="",  # filled in from the station-side CSV and merged later
        agg_time_ms=round(agg_time_ms, 4),
        dec_time_ms=round(dec_time_ms, 4),
        ciphertext_bytes_per_station=payload_bytes_per_station,
        rmse=round(r, 6),
        mae=round(m, 6),
    )
    logger.log(row)
    print(f"[server] n={n_stations} trial={trial_id} agg={agg_time_ms:.2f}ms dec={dec_time_ms:.2f}ms "
          f"rmse={r:.4f} mae={m:.4f}")
    return row


def _cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", choices=["bfv", "paillier", "dp"], required=True)
    parser.add_argument("--n-stations", type=int, required=True)
    parser.add_argument("--trial-id", type=int, required=True)
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    # Placeholder ground truth -- replace with the real summed test-window
    # target for this trial, matching exactly what the stations predicted.
    ground_truth = np.zeros(24)

    logger = CsvLogger(args.out)
    run_server(
        args.scheme, args.n_stations, args.trial_id, args.port,
        ground_truth, logger,
    )


if __name__ == "__main__":
    _cli()
