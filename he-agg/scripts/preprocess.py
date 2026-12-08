#!/usr/bin/env python
"""
Step 2. Turns raw sessions into windowed, split, per-station datasets and
caches them to disk as a pickle (dict of station_id -> {"train": (X,y), ...}).

    python scripts/preprocess.py --sessions data/sessions.parquet --out data/windows.pkl
"""
import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from heagg.data.windowing import sessions_to_load_series, build_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", default="data/sessions.parquet")
    parser.add_argument("--out", default="data/windows.pkl")
    args = parser.parse_args()

    sessions = pd.read_parquet(args.sessions)
    load_series = sessions_to_load_series(sessions)
    dataset = build_dataset(load_series)

    n_usable = sum(1 for v in dataset.values() if len(v["train"][0]) > 0)
    print(f"Built windows for {len(dataset)} stations ({n_usable} with usable training windows)")

    with open(args.out, "wb") as f:
        pickle.dump(dataset, f)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
