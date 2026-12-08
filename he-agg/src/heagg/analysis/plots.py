"""
Builds the comparison figures from the three experiment CSVs
(results/bfv_heagg.csv, results/paillier.csv, results/dp.csv).

Run via scripts/make_figures.py after all three experiments have produced
real data -- these functions will happily plot synthetic/placeholder data
too, which is useful for checking the figure layout before your real runs
finish, but don't mistake that for a real result.
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_all_results(results_dir: str = "results") -> pd.DataFrame:
    frames = []
    for fname in ["bfv_heagg.csv", "paillier.csv", "dp.csv"]:
        path = os.path.join(results_dir, fname)
        if os.path.exists(path):
            frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError(f"No result CSVs found in {results_dir}")
    return pd.concat(frames, ignore_index=True)


def accuracy_comparison_bar(df: pd.DataFrame, out_path: str, n_stations: int = 500):
    """Grouped bar: RMSE and MAE per scheme, at a fixed station count.
    For the DP scheme, uses the row with epsilon closest to 1.0 unless
    told otherwise -- DP accuracy depends on epsilon, the other two don't.
    """
    subset = df[df["n_stations"] == n_stations].copy()
    rows = []
    for scheme in subset["scheme"].unique():
        s = subset[subset["scheme"] == scheme]
        if scheme == "dp" and "epsilon" in s.columns and s["epsilon"].notna().any():
            s = s.iloc[(s["epsilon"] - 1.0).abs().argsort()[:1]]
        rows.append({"scheme": scheme, "rmse": s["rmse"].mean(), "mae": s["mae"].mean()})
    plot_df = pd.DataFrame(rows)

    x = np.arange(len(plot_df))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - width / 2, plot_df["rmse"], width, label="RMSE")
    ax.bar(x + width / 2, plot_df["mae"], width, label="MAE")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["scheme"])
    ax.set_ylabel("Error (kWh)")
    ax.set_title(f"Accuracy comparison at n={n_stations} stations")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def latency_comparison_bar(df: pd.DataFrame, out_path: str, n_stations: int = 500):
    """Grouped bar: encryption / aggregation / decryption time per scheme."""
    subset = df[df["n_stations"] == n_stations].copy()
    grouped = subset.groupby("scheme")[["enc_time_ms", "agg_time_ms", "dec_time_ms"]].mean()

    x = np.arange(len(grouped))
    width = 0.25
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, col in enumerate(["enc_time_ms", "agg_time_ms", "dec_time_ms"]):
        ax.bar(x + (i - 1) * width, grouped[col], width, label=col.replace("_time_ms", ""))
    ax.set_xticks(x)
    ax.set_xticklabels(grouped.index)
    ax.set_ylabel("Time (ms)")
    ax.set_yscale("log")
    ax.set_title(f"Per-operation latency at n={n_stations} stations")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def dp_tradeoff_curve(df: pd.DataFrame, out_path: str, heagg_mae_reference: float | None = None):
    """MAE vs. epsilon for the DP scheme, with HE-AGG's flat (epsilon-
    independent) accuracy drawn as a horizontal reference line.
    """
    dp_df = df[df["scheme"] == "dp"].copy()
    if dp_df.empty:
        raise ValueError("No DP rows found -- run the DP experiment first.")
    curve = dp_df.groupby("epsilon")["mae"].mean().sort_index()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(curve.index, curve.values, marker="o", label="DP (Gaussian mechanism)")
    if heagg_mae_reference is not None:
        ax.axhline(heagg_mae_reference, color="red", linestyle="--", label="HE-AGG (BFV)")
    ax.set_xlabel(r"Privacy budget $\epsilon$")
    ax.set_ylabel("MAE (kWh)")
    ax.set_xscale("log")
    ax.set_title("Privacy-utility tradeoff: DP vs. HE-AGG")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def scalability_plot(df: pd.DataFrame, out_path: str):
    """Aggregation latency vs. number of stations, one line per scheme,
    with a linear fit + R^2 annotation (reviewers asked for this).
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    for scheme in df["scheme"].unique():
        s = df[df["scheme"] == scheme].groupby("n_stations")["agg_time_ms"].mean().sort_index()
        ax.plot(s.index, s.values, marker="o", label=scheme)

        if len(s) >= 2:
            coeffs = np.polyfit(s.index, s.values, 1)
            fit = np.poly1d(coeffs)
            residuals = s.values - fit(s.index)
            ss_res = np.sum(residuals**2)
            ss_tot = np.sum((s.values - np.mean(s.values)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
            ax.plot(s.index, fit(s.index), linestyle=":", alpha=0.5,
                     label=f"{scheme} fit (R2={r2:.3f})")

    ax.set_xlabel("Number of stations")
    ax.set_ylabel("Aggregation time (ms)")
    ax.set_title("Scalability across schemes")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
