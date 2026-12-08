"""
Alternative REAL data source (no API token): static snapshot of ACN-Data at
https://github.com/tongxin-li/ACN-Data-Static (real per-session time series
from Caltech / JPL). Sessions are reconstructed from each gzip CSV:
arrival = first timestamp, departure = last timestamp,
energy = max cumulative "Energy Delivered (kWh)". The station id is the
dash-joined numeric prefix of the filename (before the ISO timestamp).

The mirror ships without a license file: check the terms at
https://ev.caltech.edu/dataset before redistributing raw data, and cite
Lee, Li, Low, ACM e-Energy '19. Data stays local (gitignored).
"""
from __future__ import annotations

import gzip
import re
import subprocess
from pathlib import Path

import pandas as pd

STATIC_REPO_URL = "https://github.com/tongxin-li/ACN-Data-Static.git"
_TIMESTAMP_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}-\d+)")


def clone_site_folders(dest_dir: str, site_paths: list[str]) -> Path:
    dest = Path(dest_dir)
    if not dest.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                        STATIC_REPO_URL, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", *site_paths], check=True)
    return dest


def station_id_from_filename(filename: str) -> str | None:
    m = _TIMESTAMP_RE.search(filename)
    if not m:
        return None
    return filename[: m.start()].rstrip("-") or None


def _parse_one_session_file(path: Path, station_id: str) -> dict | None:
    try:
        with gzip.open(path, "rt") as f:
            df = pd.read_csv(f)
    except Exception:
        return None
    if df.empty or df.shape[1] < 2 or "Energy Delivered (kWh)" not in df.columns:
        return None
    df = df.rename(columns={df.columns[0]: "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"])
    if df.empty:
        return None
    energy = pd.to_numeric(df["Energy Delivered (kWh)"], errors="coerce").max()
    if pd.isna(energy):
        return None
    return {
        "station_id": station_id,
        "user_id": None,
        "arrival": df["timestamp"].iloc[0].tz_localize(None),
        "departure": df["timestamp"].iloc[-1].tz_localize(None),
        "energy_delivered_kwh": float(energy),
    }


def parse_site_folder(folder: Path, site_label: str) -> pd.DataFrame:
    rows = []
    for f in sorted(folder.glob("*.csv.gz")):
        sid = station_id_from_filename(f.name)
        if sid is None:
            continue
        row = _parse_one_session_file(f, f"{site_label}-{sid}")
        if row is not None:
            rows.append(row)
    return pd.DataFrame(rows)


def load_real_static_sessions(site_paths: list[str], cache_dir: str = "data/_acn_static_repo") -> pd.DataFrame:
    repo_dir = clone_site_folders(cache_dir, site_paths)
    frames = [parse_site_folder(repo_dir / p, Path(p).name) for p in site_paths if (repo_dir / p).exists()]
    if not frames:
        raise RuntimeError(f"No session files found under {site_paths}")
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["arrival", "departure", "energy_delivered_kwh"])
    return df[df["departure"] > df["arrival"]].reset_index(drop=True)
