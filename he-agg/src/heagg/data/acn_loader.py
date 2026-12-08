"""
ACN-Data loading utilities.

Real data: requires a free API token from https://ev.caltech.edu (register,
then set the ACN_API_TOKEN environment variable or pass token= explicitly).

Synthetic fallback: generate_synthetic_sessions() produces plausible-shaped
session data so the rest of the pipeline is runnable and testable without
network access or a token. DO NOT use synthetic data for any number you
report in the paper -- it exists only so you can develop and test the code
end-to-end before the real pull.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ACNConfig:
    site: str = "caltech"
    start: str = "2019-01-01"
    end: str = "2020-06-01"
    token: str | None = None


def fetch_acn_sessions(config: ACNConfig) -> pd.DataFrame:
    """Pull real session data from ACN-Data via the acnportal client.

    Returns a DataFrame with columns:
        station_id, user_id, arrival, departure, energy_delivered_kwh
    """
    try:
        from acnportal import acndata
    except ImportError as e:
        raise ImportError(
            "acnportal is not installed. Run: pip install acnportal"
        ) from e

    token = config.token or os.environ.get("ACN_API_TOKEN")
    if not token:
        raise ValueError(
            "No ACN API token provided. Register for free at "
            "https://ev.caltech.edu and set ACN_API_TOKEN, or pass "
            "ACNConfig(token=...)."
        )

    client = acndata.DataClient(api_token=token)
    sessions = client.get_sessions(config.site, start=config.start, end=config.end)

    rows = []
    for s in sessions:
        rows.append(
            {
                "station_id": s.get("stationID"),
                "user_id": s.get("userID"),
                "arrival": pd.to_datetime(s.get("connectionTime")),
                "departure": pd.to_datetime(s.get("disconnectTime")),
                "energy_delivered_kwh": s.get("kWhDelivered", 0.0),
            }
        )
    df = pd.DataFrame(rows).dropna(subset=["station_id", "arrival", "departure"])
    return df


def generate_synthetic_sessions(
    n_stations: int = 50,
    n_days: int = 180,
    sessions_per_station_per_day: float = 1.2,
    seed: int = 0,
) -> pd.DataFrame:
    """Synthetic session generator for development/testing ONLY.

    Shapes sessions with a plausible morning-arrival / evening-departure
    bias so the downstream windowing and model code has realistic-looking
    structure to work against before you plug in the real ACN pull.
    """
    rng = np.random.default_rng(seed)
    rows = []
    base_date = pd.Timestamp("2024-01-01")

    for station in range(n_stations):
        station_id = f"SYN-{station:04d}"
        for day in range(n_days):
            n_sessions = rng.poisson(sessions_per_station_per_day)
            for _ in range(n_sessions):
                arrival_hour = rng.normal(9, 3) % 24
                duration_hours = max(0.25, rng.exponential(3.0))
                arrival = base_date + pd.Timedelta(days=day, hours=arrival_hour)
                departure = arrival + pd.Timedelta(hours=duration_hours)
                energy = max(0.1, rng.normal(8.0, 3.0))
                rows.append(
                    {
                        "station_id": station_id,
                        "user_id": f"U-{rng.integers(0, 500):04d}",
                        "arrival": arrival,
                        "departure": departure,
                        "energy_delivered_kwh": energy,
                    }
                )
    return pd.DataFrame(rows)


def load_or_generate(cache_path: str, config: ACNConfig | None = None, synthetic: bool = False) -> pd.DataFrame:
    """Convenience loader: cache > real fetch > synthetic fallback."""
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    if synthetic:
        df = generate_synthetic_sessions()
    else:
        if config is None:
            config = ACNConfig()
        df = fetch_acn_sessions(config)

    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    df.to_parquet(cache_path)
    return df
