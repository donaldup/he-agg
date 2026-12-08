"""
Turns raw session-level data into the per-station, fixed-window time series
HE-AGG's model consumes: 48-step (12h @ 15-min) lookback, 24-step (6h) horizon.

This matches the windowing described in the paper's Section V-A. If you
change lookback/horizon here, update the paper text and the model's input
shape together -- they must stay in sync.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LOOKBACK_STEPS = 48   # 12 hours at 15-minute resolution
HORIZON_STEPS = 24    # 6 hours ahead
FREQ = "15min"


def sessions_to_load_series(sessions: pd.DataFrame) -> pd.DataFrame:
    """Convert session rows into a per-station, per-15-min-bucket load series.

    Energy delivered during a session is spread uniformly across the
    15-minute buckets it overlaps, which is a standard simplification for
    this kind of session-to-load-curve conversion.
    """
    frames = []
    for station_id, group in sessions.groupby("station_id"):
        idx_min = group["arrival"].min().floor(FREQ)
        idx_max = group["departure"].max().ceil(FREQ)
        full_index = pd.date_range(idx_min, idx_max, freq=FREQ)
        load = pd.Series(0.0, index=full_index)

        for _, row in group.iterrows():
            start, end = row["arrival"], row["departure"]
            if end <= start:
                continue
            duration_h = (end - start).total_seconds() / 3600.0
            rate_kwh_per_bucket = row["energy_delivered_kwh"] / max(duration_h / 0.25, 1.0)
            bucket_range = pd.date_range(start.floor(FREQ), end.ceil(FREQ), freq=FREQ)
            load.loc[bucket_range] += rate_kwh_per_bucket

        df = load.rename("load_kwh").to_frame()
        df["station_id"] = station_id
        frames.append(df)

    out = pd.concat(frames).reset_index().rename(columns={"index": "timestamp"})
    return out


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour_sin"] = np.sin(2 * np.pi * df["timestamp"].dt.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["timestamp"].dt.hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["timestamp"].dt.dayofweek / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["timestamp"].dt.dayofweek / 7)
    return df


FEATURE_COLUMNS = ["load_kwh", "hour_sin", "hour_cos", "dow_sin", "dow_cos"]


def make_windows(
    station_df: pd.DataFrame,
    lookback: int = LOOKBACK_STEPS,
    horizon: int = HORIZON_STEPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, y) windows for a single station's time-ordered series.

    X: (n_windows, lookback, n_features)
    y: (n_windows, horizon)  -- future load_kwh values
    """
    values = station_df[FEATURE_COLUMNS].values
    load_only = station_df["load_kwh"].values

    X, y = [], []
    n = len(station_df)
    for t in range(lookback, n - horizon + 1):
        X.append(values[t - lookback : t])
        y.append(load_only[t : t + horizon])

    if not X:
        return np.empty((0, lookback, len(FEATURE_COLUMNS))), np.empty((0, horizon))
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def time_ordered_split(
    station_df: pd.DataFrame, train_frac: float = 0.8, val_frac: float = 0.1
) -> dict[str, pd.DataFrame]:
    """Time-ordered 80/10/10 split -- train on the past, test on the future.

    Never shuffle before this split; a random split would leak future
    information into training and inflate reported accuracy.
    """
    n = len(station_df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return {
        "train": station_df.iloc[:train_end],
        "val": station_df.iloc[train_end:val_end],
        "test": station_df.iloc[val_end:],
    }


def build_dataset(load_series_df: pd.DataFrame) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Build the full per-station windowed dataset.

    Returns: {station_id: {"train": (X, y), "val": (X, y), "test": (X, y)}}
    """
    load_series_df = add_time_features(load_series_df)
    dataset = {}
    for station_id, group in load_series_df.groupby("station_id"):
        group = group.sort_values("timestamp")
        splits = time_ordered_split(group)
        dataset[station_id] = {
            name: make_windows(split_df) for name, split_df in splits.items()
        }
    return dataset
