#!/usr/bin/env python
"""
Step 1 of the pipeline (see README). Pulls real ACN-Data (needs
ACN_API_TOKEN) or generates synthetic data for development with --synthetic.

    python scripts/download_data.py --out data/sessions.parquet
    python scripts/download_data.py --out data/sessions.parquet --synthetic
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from heagg.data.acn_loader import ACNConfig, fetch_acn_sessions, generate_synthetic_sessions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/sessions.parquet")
    parser.add_argument("--synthetic", action="store_true",
                         help="Use synthetic data instead of the real ACN API (dev/test only).")
    parser.add_argument("--site", default="caltech")
    parser.add_argument("--start", default="2019-01-01")
    parser.add_argument("--end", default="2020-06-01")
    args = parser.parse_args()

    if args.synthetic:
        print("WARNING: generating SYNTHETIC session data. Do not use any "
              "number derived from this for the paper.")
        df = generate_synthetic_sessions()
    else:
        df = fetch_acn_sessions(ACNConfig(site=args.site, start=args.start, end=args.end))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out)
    print(f"Saved {len(df)} sessions across {df['station_id'].nunique()} stations to {args.out}")


if __name__ == "__main__":
    main()
