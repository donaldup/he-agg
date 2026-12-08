from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class AggregationScheme(ABC):
    """Common interface for HE-AGG (BFV), Paillier, and DP baselines, so
    the station/server network code and the benchmarking harness can treat
    all three uniformly.
    """

    name: str

    @abstractmethod
    def encrypt(self, vector: np.ndarray, station_idx: int):
        """Station-side: turn a plaintext prediction vector into whatever
        this scheme sends over the wire."""

    @abstractmethod
    def aggregate(self, payloads: list):
        """Server-side: combine payloads from all stations into one
        aggregated payload, without ever seeing plaintext values."""

    @abstractmethod
    def decrypt(self, aggregated_payload) -> np.ndarray:
        """Grid-operator-side: recover the aggregated plaintext vector."""

    @abstractmethod
    def payload_size_bytes(self, payload) -> int:
        """Size of one station's payload, for communication-cost logging."""
