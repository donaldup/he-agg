#!/usr/bin/env python
"""
Orchestrates ONE real round of station_node -> aggregation_server when you
only own one physical RPi 4: this script runs ON THE PI and loops through
station indices sequentially, each one doing a real encrypt + real socket
send to the Xeon server. The server side (aggregation_server.py) must
already be running on the Xeon before you start this.

This is a legitimate, commonly-used experimental setup for hardware-
validated FHE papers with limited device budgets -- just say so explicitly
in your methodology text ("encryption timings are per-station sequential
measurements on a single RPi 4"), rather than implying N parallel devices.

Run on the Xeon first:
    python -m heagg.network.aggregation_server --scheme bfv --n-stations 50 \
        --trial-id 0 --port 9000 --out results/bfv_heagg.csv

Then on the Pi:
    python scripts/run_round_single_pi.py --scheme bfv --n-stations 50 \
        --server-host <xeon-ip> --server-port 9000
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from heagg.network.station_node import run_station


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", choices=["bfv", "paillier", "dp"], required=True)
    parser.add_argument("--n-stations", type=int, required=True)
    parser.add_argument("--server-host", required=True)
    parser.add_argument("--server-port", type=int, default=9000)
    args = parser.parse_args()

    results = []
    for station_idx in range(args.n_stations):
        # Replace this with a real model inference call on this station's
        # real test window instead of random data.
        rng = np.random.default_rng(station_idx)
        prediction = rng.uniform(0, 10, size=24)

        result = run_station(
            args.scheme, prediction, station_idx, args.n_stations,
            args.server_host, args.server_port,
        )
        results.append(result)
        print(f"station {station_idx}: enc={result['enc_time_ms']:.2f}ms "
              f"net={result['network_time_ms']:.2f}ms")

    enc_times = [r["enc_time_ms"] for r in results]
    print(f"\nRound complete. Mean encryption time: {np.mean(enc_times):.2f}ms "
          f"over {len(results)} sequential stations.")


if __name__ == "__main__":
    main()
