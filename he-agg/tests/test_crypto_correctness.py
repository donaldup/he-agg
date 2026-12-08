"""
Correctness tests: every scheme must recover the true sum of station
vectors (within the expected tolerance for that scheme). Run these BEFORE
trusting any benchmark numbers -- a fast-but-wrong implementation would
otherwise silently produce fake "good" results.

    pytest tests/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from heagg.crypto.bfv_scheme import BFVScheme
from heagg.crypto.paillier_scheme import PaillierScheme
from heagg.crypto.dp_scheme import SecureAggDPScheme


def make_station_vectors(n_stations: int, vector_len: int = 24, seed: int = 0):
    rng = np.random.default_rng(seed)
    return [rng.uniform(0, 10, size=vector_len) for _ in range(n_stations)]


def test_bfv_recovers_exact_sum():
    vectors = make_station_vectors(n_stations=5)
    true_sum = np.sum(vectors, axis=0)

    scheme = BFVScheme()
    payloads = [scheme.encrypt(v, i) for i, v in enumerate(vectors)]
    agg = scheme.aggregate(payloads)
    result = scheme.decrypt(agg)

    # Exact up to the integer-scaling round-trip (scale=1000 by default)
    np.testing.assert_allclose(result, true_sum, atol=5e-3 * len(vectors))


def test_paillier_recovers_exact_sum():
    vectors = make_station_vectors(n_stations=5)
    true_sum = np.sum(vectors, axis=0)

    scheme = PaillierScheme(key_length=1024)  # smaller key for fast tests
    payloads = [scheme.encrypt(v, i) for i, v in enumerate(vectors)]
    agg = scheme.aggregate(payloads)
    result = scheme.decrypt(agg)

    np.testing.assert_allclose(result, true_sum, atol=5e-3 * len(vectors))


def test_dp_masks_cancel_exactly_with_zero_noise():
    """With sigma effectively zero (huge epsilon), the ONLY thing left
    after aggregation should be the true sum -- this isolates and proves
    the pairwise-mask cancellation independently of the DP noise.
    """
    n_stations = 6
    vectors = make_station_vectors(n_stations=n_stations)
    true_sum = np.sum(vectors, axis=0)

    scheme = SecureAggDPScheme(n_stations=n_stations, sensitivity=1.0, epsilon=1e6, master_seed=42)
    payloads = [scheme.encrypt(v, i) for i, v in enumerate(vectors)]
    agg = scheme.aggregate(payloads)
    result = scheme.decrypt(agg)

    # atol here must be >> the theoretical residual noise std at this
    # epsilon (sigma/sqrt(n) per station, summed over n stations), not
    # exactly zero -- epsilon=1e6 makes sigma tiny but not literally zero.
    np.testing.assert_allclose(result, true_sum, atol=1e-3)


def test_dp_noise_scales_with_epsilon():
    """Smaller epsilon (more privacy) must mean larger noise / larger
    expected error -- a basic sanity check on the DP calibration."""
    n_stations = 10
    vectors = make_station_vectors(n_stations=n_stations)
    true_sum = np.sum(vectors, axis=0)

    errors = {}
    for epsilon in [0.1, 10.0]:
        scheme = SecureAggDPScheme(n_stations=n_stations, sensitivity=5.0, epsilon=epsilon, master_seed=1)
        payloads = [scheme.encrypt(v, i) for i, v in enumerate(vectors)]
        result = scheme.decrypt(scheme.aggregate(payloads))
        errors[epsilon] = np.mean(np.abs(result - true_sum))

    assert errors[0.1] > errors[10.0], "smaller epsilon should mean larger error"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
