"""
Paillier additive-homomorphic baseline (pip install phe).

Unlike BFV with SIMD batching, Paillier encrypts one value at a time, so a
24-value prediction vector becomes 24 separate ciphertexts per station.
This is itself a result worth reporting: Paillier ciphertexts are exact
and the scheme is simpler, but per-value encryption (no batching) tends
to cost more in communication than BFV's packed ciphertexts, even though
Paillier wins on per-operation latency at small scale. Let the real
numbers from your CSVs settle which trade-off actually dominates --
don't assume the answer before running it.
"""
from __future__ import annotations

import numpy as np
from phe import paillier

from heagg.crypto.base import AggregationScheme


class PaillierScheme(AggregationScheme):
    name = "paillier"

    def __init__(self, key_length: int = 2048, scale: int = 1000):
        self.scale = scale
        self.key_length = key_length
        self.public_key, self._private_key = paillier.generate_paillier_keypair(n_length=key_length)

    def encrypt(self, vector: np.ndarray, station_idx: int) -> list:
        scaled = [int(round(v * self.scale)) for v in vector]
        return [self.public_key.encrypt(v) for v in scaled]

    def aggregate(self, payloads: list[list]) -> list:
        agg = payloads[0]
        for cts in payloads[1:]:
            agg = [a + b for a, b in zip(agg, cts)]
        return agg

    def decrypt(self, aggregated_payload: list) -> np.ndarray:
        return np.array([self._private_key.decrypt(c) for c in aggregated_payload]) / self.scale

    def payload_size_bytes(self, payload: list) -> int:
        # Paillier ciphertexts live in Z*_{n^2}; each value serializes to
        # roughly 2 * key_length bits. Computed analytically rather than
        # from Python object size, which would include interpreter overhead
        # irrelevant to the real wire format.
        bytes_per_value = (self.key_length * 2) // 8
        return bytes_per_value * len(payload)
