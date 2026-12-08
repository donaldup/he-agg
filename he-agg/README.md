# HE-AGG

Privacy-preserving aggregation of EV charging load predictions in V2G networks,
using depth-0 BFV fully homomorphic encryption. Companion implementation for
the paper *"HE-AGG: Homomorphic Encryption for Privacy-Preserving Aggregation
of EV Charging Load Predictions in V2G Networks"* (Hounkanrin & Lu).

This repository implements and benchmarks three privacy mechanisms for the
same aggregation problem, on the same data and model, so they can be compared
head-to-head:

| Scheme | Module | What it is |
|---|---|---|
| **HE-AGG (ours)** | `heagg.crypto.bfv_scheme` | Depth-0 BFV, via [TenSEAL](https://github.com/OpenMined/TenSEAL) |
| Paillier baseline | `heagg.crypto.paillier_scheme` | Additive homomorphic encryption, via [python-paillier](https://github.com/data61/python-paillier) |
| DP baseline | `heagg.crypto.dp_scheme` | Gaussian mechanism + real pairwise secure-aggregation masking |

## Project layout

```
he-agg/
├── src/heagg/
│   ├── data/          # ACN-Data loading + windowing
│   ├── models/        # TCN-GRU forecasting model
│   ├── crypto/         # the three privacy schemes (common interface in base.py)
│   ├── network/        # real socket client (station) / server (aggregator)
│   └── analysis/       # metrics, CSV logging, figures
├── scripts/            # CLI entry points, one per pipeline stage
├── tests/               # correctness tests for all three schemes
├── data/, checkpoints/, results/, figures/   # generated artifacts (gitignored)
```

## Setup

```bash
git clone <this-repo>
cd he-agg
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # makes `heagg` importable everywhere
pytest tests/             # confirm the crypto is actually correct before trusting any benchmark
```

## Pipeline (run in order)

### 1. Data

**Option A (recommended, no token): real ACN-Data static snapshot.** Pulls real
Caltech sessions from the public mirror
[tongxin-li/ACN-Data-Static](https://github.com/tongxin-li/ACN-Data-Static):

```bash
python scripts/fetch_real_static_data.py --out data/sessions.parquet
```

The default pulls two real Caltech sites (LIGO_01 and S_Wilson_Garage_01:
2,861 sessions, 12 stations, 2019-03 to 2020-12). Add more with
`--sites "time series data/caltech/California_Garage_02"` (≈15.6k files).
Only 12 distinct stations in the default pull: scalability runs with more
stations re-sample real test windows with replacement — say so in the paper.

**Option B: official API.**

Real data needs a free API token from [ev.caltech.edu](https://ev.caltech.edu):

```bash
export ACN_API_TOKEN=your_token_here
python scripts/download_data.py --out data/sessions.parquet
```

For development without a token, use `--synthetic` (⚠️ **never report numbers
from synthetic data in the paper** — it exists purely so the rest of the
pipeline is testable before you have real data):

```bash
python scripts/download_data.py --out data/sessions.parquet --synthetic
```

### 2. Preprocessing

Builds the 48-step lookback / 24-step horizon windows per station, with a
time-ordered 80/10/10 split (never shuffled — shuffling would leak future
data into training):

```bash
python scripts/preprocess.py --sessions data/sessions.parquet --out data/windows.pkl
```

### 3. Model training

```bash
python scripts/train_model.py --windows data/windows.pkl --out checkpoints/model.pt
```

This prints your **real plaintext baseline** RMSE/MAE — this is the real
Table I number, replacing the placeholder in the paper draft.

### 4. DP sensitivity (needed before running the DP baseline)

```bash
python scripts/compute_sensitivity.py --sessions data/sessions.parquet
```

Use the printed value, not a guessed constant, when running the DP experiment.

### 5. Benchmarks

**Quick local sanity check** (single process, any machine — good for
iterating, but NOT the number to report as hardware latency):

```bash
python scripts/run_local_experiment.py --scheme bfv --out results/bfv_heagg.csv
python scripts/run_local_experiment.py --scheme paillier --out results/paillier.csv
python scripts/run_local_experiment.py --scheme dp --out results/dp.csv --sensitivity <value from step 4>
```

**Real hardware measurement** (what the paper actually reports): run the
server on the Xeon, the station(s) on the RPi 4(s).

On the Xeon:
```bash
python -m heagg.network.aggregation_server --scheme bfv --n-stations 50 \
    --trial-id 0 --port 9000 --out results/bfv_heagg.csv
```

On the Pi (one physical Pi, looping sequentially through station indices —
a standard, defensible setup for hardware-constrained FHE papers; state this
explicitly in the methodology):
```bash
python scripts/run_round_single_pi.py --scheme bfv --n-stations 50 \
    --server-host <xeon-ip> --server-port 9000
```

Repeat across the station-count grid (10/50/100/250/500) and trial count
(100) to reproduce Tables II–III, and across the three schemes for the
head-to-head comparison.

### 6. Figures

Once `results/bfv_heagg.csv`, `results/paillier.csv`, and `results/dp.csv`
all contain real measurements:

```bash
python scripts/make_figures.py
```

Produces `figures/accuracy_comparison.png`, `figures/latency_comparison.png`,
`figures/dp_tradeoff.png`, and `figures/scalability.png` (with linear fit +
R²), ready to embed in the paper.

## Threat model

See the paper, Section III-B. In short: this protocol provides confidentiality
of individual station predictions against the aggregation server and the
network, not against the key-holding grid operator itself (standard BFV is a
single-key scheme). Threshold decryption is identified as future work to
close that gap — see `heagg/crypto/bfv_scheme.py` docstring.

## Status / honesty notes

This repository was built out incrementally while preparing the paper for
submission. A few things are explicitly flagged in code comments and should
be resolved before citing numbers from this repo in the paper:

- `heagg/data/acn_loader.generate_synthetic_sessions` exists for development
  only — real results must come from the real ACN-Data pull.
- `scripts/run_local_experiment.py` is for fast iteration, not for the
  hardware latency numbers reported in the paper — those come from the real
  `station_node.py` / `aggregation_server.py` split run across actual devices.
- `heagg/crypto/dp_scheme.SecureAggDPScheme` needs a real `sensitivity` value
  from `scripts/compute_sensitivity.py`, not a guessed constant.

## License

MIT — see `LICENSE`.

## Citation

```bibtex
@article{hounkanrin2026heagg,
  title   = {HE-AGG: Homomorphic Encryption for Privacy-Preserving Aggregation of EV Charging Load Predictions in V2G Networks},
  author  = {Hounkanrin, Rodney Donald and Lu, Lin},
  journal = {IEEE Transactions on Smart Grid},
  year    = {2026},
  note    = {Under review}
}
```
