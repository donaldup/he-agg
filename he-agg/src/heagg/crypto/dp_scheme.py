"""
Differential-privacy baseline: Gaussian mechanism + real pairwise secure-
aggregation masking (Bonawitz-style), matching what PRoFL-IoV and similar
FL+DP systems use for aggregation-time privacy.

Masking: every pair of stations (i, j) shares a seed (here derived
deterministically via SHA-256 of their indices + a master seed, standing
in for a real key-agreement step like Diffie-Hellman in a production
system). Station i adds +mask_ij, station j adds -mask_ij, so when the
server sums everything, every pairwise mask cancels exactly and only the
true sum (plus the intentional DP noise) survives. This is a real
cancellation, not a stub -- verify it yourself with
tests/test_crypto_correctness.py.

Noise: Gaussian mechanism for (epsilon, delta)-DP on a sum query. Total
noise variance is split evenly across stations (each adds independent
noise with variance sigma^2 / n) so the aggregated noise variance is
sigma^2, matching the single-query DP guarantee.
"""
from __future__ import annotations

import hashlib

import numpy as np

from heagg.crypto.base import AggregationScheme


def gaussian_sigma(epsilon: float, delta: float, sensitivity: float) -> float:
    return (sensitivity * np.sqrt(2 * np.log(1.25 / delta))) / epsilon


class SecureAggDPScheme(AggregationScheme):
    name = "dp"

    def __init__(
        self,
        n_stations: int,
        sensitivity: float,
        vector_len: int = 24,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        master_seed: int = 0,
    ):
        """
        sensitivity: the max possible change in the SUMMED vector from any
        one station's contribution -- derive this from your real data as
        the max single-station hourly load (see scripts/compute_sensitivity.py),
        not a guessed constant.
        """
        self.n = n_stations
        self.sensitivity = sensitivity
        self.vector_len = vector_len
        self.epsilon = epsilon
        self.delta = delta
        self.master_seed = master_seed
        self.sigma = gaussian_sigma(epsilon, delta, sensitivity)

    def _pair_seed(self, i: int, j: int) -> int:
        lo, hi = min(i, j), max(i, j)
        h = hashlib.sha256(f"{self.master_seed}-{lo}-{hi}".encode()).digest()
        return int.from_bytes(h[:8], "big")

    def _station_mask(self, station_idx: int) -> np.ndarray:
        """Sum of pairwise masks for this station; cancels exactly when all
        stations' outputs are summed at the server."""
        mask = np.zeros(self.vector_len)
        for other in range(self.n):
            if other == station_idx:
                continue
            seed = self._pair_seed(station_idx, other)
            rng = np.random.default_rng(seed)
            m = rng.normal(0, self.sensitivity, size=self.vector_len)
            mask += m if station_idx < other else -m
        return mask

    def encrypt(self, vector: np.ndarray, station_idx: int) -> np.ndarray:
        rng = np.random.default_rng(self.master_seed * 1_000_003 + station_idx)
        # split total noise variance sigma^2 evenly across n stations so the
        # SUM has variance sigma^2, not n * sigma^2
        per_station_noise = rng.normal(0, self.sigma / np.sqrt(self.n), size=self.vector_len)
        mask = self._station_mask(station_idx)
        return vector + per_station_noise + mask

    def aggregate(self, payloads: list[np.ndarray]) -> np.ndarray:
        return np.sum(payloads, axis=0)  # pairwise masks cancel here by construction

    def decrypt(self, aggregated_payload: np.ndarray) -> np.ndarray:
        return aggregated_payload  # already plaintext-equivalent (mask-free) after aggregation

    def payload_size_bytes(self, payload: np.ndarray) -> int:
        return payload.nbytes  # plain float64 vector, no ciphertext expansion
