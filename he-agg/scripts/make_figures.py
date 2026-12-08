#!/usr/bin/env python
"""
Builds every comparison figure discussed for the paper from
results/*.csv. Run this last, after bfv_heagg.csv, paillier.csv, and
dp.csv all contain real measurements.

    python scripts/make_figures.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from heagg.analysis.plots import (
    load_all_results, accuracy_comparison_bar, latency_comparison_bar,
    dp_tradeoff_curve, scalability_plot,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--n-stations", type=int, default=500)
    args = parser.parse_args()

    Path(args.figures_dir).mkdir(parents=True, exist_ok=True)
    df = load_all_results(args.results_dir)

    accuracy_comparison_bar(df, f"{args.figures_dir}/accuracy_comparison.png", n_stations=args.n_stations)
    latency_comparison_bar(df, f"{args.figures_dir}/latency_comparison.png", n_stations=args.n_stations)
    scalability_plot(df, f"{args.figures_dir}/scalability.png")

    bfv_rows = df[df["scheme"] == "bfv_heagg"]
    heagg_mae = bfv_rows["mae"].mean() if not bfv_rows.empty else None
    if "dp" in df["scheme"].unique():
        dp_tradeoff_curve(df, f"{args.figures_dir}/dp_tradeoff.png", heagg_mae_reference=heagg_mae)

    print(f"Figures saved to {args.figures_dir}/")


if __name__ == "__main__":
    main()
