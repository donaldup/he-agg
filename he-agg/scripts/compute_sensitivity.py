#!/usr/bin/env python
"""
Computes the DP sensitivity constant for scripts/run_local_experiment.py
and heagg.crypto.dp_scheme from real data: the max possible change in the
SUMMED hourly load vector from any single station's contribution, i.e.
the max single-station hourly load observed in the dataset.

    python scripts/compute_sensitivity.py --sessions data/sessions.parquet
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from heagg.data.windowing import sessions_to_load_series


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", default="data/sessions.parquet")
    args = parser.parse_args()

    sessions = pd.read_parquet(args.sessions)
    load_series = sessions_to_load_series(sessions)
    max_per_station = load_series.groupby("station_id")["load_kwh"].max()
    sensitivity = float(max_per_station.max())

    print(f"Max single-station 15-min-bucket load observed: {sensitivity:.4f} kWh")
    print(f"Use this as `sensitivity=` in SecureAggDPScheme(...) -- "
          f"do not use the 10.0 placeholder.")


if __name__ == "__main__":
    main()
