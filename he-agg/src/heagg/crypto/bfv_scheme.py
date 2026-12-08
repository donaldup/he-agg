"""
HE-AGG's core scheme: BFV, depth-0 (addition-only), via TenSEAL (a Python
wrapper around Microsoft SEAL -- pip install tenseal).

This implements exactly the protocol in the paper's Section IV-C:
  1. GO generates (pk, sk); public context (no secret key) goes to stations/AS.
  2. Each station scales its prediction vector to integers and encrypts it
     with the public context.
  3. The AS sums ciphertexts homomorphically -- no multiplication, hence
     depth-0, hence no bootstrapping.
  4. The GO decrypts the aggregate with its secret key.

If your installed TenSEAL version's API differs slightly (method names do
shift between releases), check https://github.com/OpenMined/TenSEAL for the
current signatures -- the protocol logic here will still be correct even if
a method name needs a one-line fix.
"""
from __future__ import annotations

import numpy as np
import tenseal as ts

from heagg.crypto.base import AggregationScheme


class BFVScheme(AggregationScheme):
    name = "bfv_heagg"

    def __init__(
        self,
        poly_modulus_degree: int = 8192,
        plain_modulus: int = 160000032769,
        scale: int = 1000,
    ):
        self.scale = scale
        self.poly_modulus_degree = poly_modulus_degree
        self.plain_modulus = plain_modulus

        # GO's full context (has the secret key) -- never shared.
        self._go_context = ts.context(
            ts.SCHEME_TYPE.BFV,
            poly_modulus_degree=poly_modulus_degree,
            plain_modulus=plain_modulus,
        )

        # Public context (no secret key) -- this is what stations and the
        # AS actually receive in a real deployment.
        self.public_context_bytes = self._go_context.serialize(save_secret_key=False)

    def encrypt(self, vector: np.ndarray, station_idx: int) -> bytes:
        """Station-side. Uses only the PUBLIC context -- stations never
        see the secret key, matching the threat model in Section III.B."""
        public_ctx = ts.context_from(self.public_context_bytes)
        scaled = [int(round(v * self.scale)) for v in vector]
        ct = ts.bfv_vector(public_ctx, scaled)
        return ct.serialize()

    def aggregate(self, payloads: list[bytes]) -> bytes:
        """Server-side. Uses only the PUBLIC context -- the AS never sees
        the secret key either, so it cannot decrypt anything it handles."""
        public_ctx = ts.context_from(self.public_context_bytes)
        cts = [ts.bfv_vector_from(public_ctx, p) for p in payloads]
        agg = cts[0]
        for c in cts[1:]:
            agg += c  # native homomorphic addition -- depth stays 0
        return agg.serialize()

    def decrypt(self, aggregated_payload: bytes) -> np.ndarray:
        """GO-side. Uses the full context WITH the secret key -- the only
        place in the whole pipeline the secret key is ever loaded."""
        ct = ts.bfv_vector_from(self._go_context, aggregated_payload)
        return np.array(ct.decrypt()) / self.scale

    def payload_size_bytes(self, payload: bytes) -> int:
        return len(payload)
