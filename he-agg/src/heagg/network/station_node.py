"""
Runs on each charging-station device (RPi 4). Encrypts one prediction
vector and sends it to the aggregation server over a plain TCP socket.

Usage (single station):
    python -m heagg.network.station_node --scheme bfv --station-idx 0 \
        --n-stations 10 --server-host 192.168.1.50 --server-port 9000

For a full round with n_stations > 1 on a single physical Pi, loop this
sequentially (see scripts/run_round_single_pi.py) -- that's a legitimate,
commonly-used experimental setup, but say so explicitly in the paper's
methodology rather than implying true parallel devices.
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


def send_payload(host: str, port: int, payload: bytes, retries: int = 3) -> float:
    """Sends one length-prefixed payload; returns wall-clock network time (ms)."""
    last_err = None
    for attempt in range(retries):
        try:
            t0 = time.perf_counter()
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.connect((host, port))
                s.sendall(len(payload).to_bytes(8, "big") + payload)
            return (time.perf_counter() - t0) * 1000
        except (ConnectionRefusedError, OSError) as e:
            last_err = e
            time.sleep(0.5)
    raise ConnectionError(f"Could not reach server after {retries} attempts: {last_err}")


def run_station(
    scheme_name: str,
    prediction_vector: np.ndarray,
    station_idx: int,
    n_stations: int,
    server_host: str,
    server_port: int,
    scheme_kwargs: dict | None = None,
    public_context_bytes: bytes | None = None,
) -> dict:
    """Encrypts prediction_vector and ships it to the server, timing the
    encryption step (the number you report as RPi 4 encryption overhead)
    separately from the network transmission time.
    """
    scheme_kwargs = scheme_kwargs or {}

    if scheme_name == "bfv":
        scheme = BFVScheme(**scheme_kwargs)
        if public_context_bytes is not None:
            scheme.public_context_bytes = public_context_bytes
    elif scheme_name == "paillier":
        # NOTE: a station cannot generate its own Paillier keypair -- the
        # public key must come from the GO. In a real multi-process
        # deployment, load the shared public key from disk/config instead
        # of instantiating a fresh keypair here. This constructor is only
        # correct when scheme_kwargs injects a pre-shared public_key.
        scheme = PaillierScheme(**scheme_kwargs)
    elif scheme_name == "dp":
        scheme = SecureAggDPScheme(n_stations=n_stations, **scheme_kwargs)
    else:
        raise ValueError(f"Unknown scheme: {scheme_name}")

    t0 = time.perf_counter()
    payload = scheme.encrypt(prediction_vector, station_idx)
    enc_time_ms = (time.perf_counter() - t0) * 1000

    serialized = pickle.dumps({"station_idx": station_idx, "payload": payload})
    network_time_ms = send_payload(server_host, server_port, serialized)

    payload_bytes = scheme.payload_size_bytes(payload)

    return {
        "scheme": scheme_name,
        "station_idx": station_idx,
        "enc_time_ms": enc_time_ms,
        "network_time_ms": network_time_ms,
        "payload_bytes": payload_bytes,
    }


def _cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", choices=["bfv", "paillier", "dp"], required=True)
    parser.add_argument("--station-idx", type=int, required=True)
    parser.add_argument("--n-stations", type=int, required=True)
    parser.add_argument("--server-host", required=True)
    parser.add_argument("--server-port", type=int, default=9000)
    args = parser.parse_args()

    # Placeholder prediction -- replace with a real model inference call,
    # e.g. heagg.models.tcn_gru loaded from checkpoints/model.pt.
    rng = np.random.default_rng(args.station_idx)
    prediction = rng.uniform(0, 10, size=24)

    result = run_station(
        args.scheme, prediction, args.station_idx, args.n_stations,
        args.server_host, args.server_port,
    )
    print(result)


if __name__ == "__main__":
    _cli()
