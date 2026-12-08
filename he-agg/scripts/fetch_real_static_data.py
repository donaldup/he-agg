#!/usr/bin/env python
"""
Fetches REAL ACN-Data sessions from the static GitHub mirror (no token).

    python scripts/fetch_real_static_data.py --out data/sessions.parquet
    # bigger: add --sites "time series data/caltech/California_Garage_02"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from heagg.data.acn_static_loader import load_real_static_sessions

DEFAULT_SITES = [
    "time series data/caltech/LIGO_01",
    "time series data/caltech/S_Wilson_Garage_01",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/sessions.parquet")
    p.add_argument("--sites", nargs="+", default=DEFAULT_SITES)
    p.add_argument("--cache-dir", default="data/_acn_static_repo")
    a = p.parse_args()
    df = load_real_static_sessions(a.sites, a.cache_dir)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out)
    print(f"{len(df)} real sessions, {df['station_id'].nunique()} stations, "
          f"{df['arrival'].min()} -> {df['arrival'].max()} saved to {a.out}")


if __name__ == "__main__":
    main()
