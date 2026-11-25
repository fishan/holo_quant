"""Classical real-valued HRR (Plate): circular convolution binding, correlation unbinding.

Complex encoder vectors are mapped to real vectors [Re, Im] of length 2 D. With Gaussian keys
(elements ~ N(0, 1/n)) unbinding by circular correlation is only approximate: the recovered
item is the original filtered by |F(K)|^2, whose similarity to the original is about 1/sqrt2.
``unitary_keys=True`` gives keys with a flat spectrum and exact unbinding.
"""
from __future__ import annotations

import numpy as np

from .backend import BackendBase, complex_to_real


class HRRBackend(BackendBase):
    name = "hrr"

    def __init__(self, dimension: int, unitary_keys: bool = False) -> None:
        self.dimension = int(dimension)
        self.internal_dimension = 2 * self.dimension
        self.unitary_keys = bool(unitary_keys)

    def prepare(self, vectors: np.ndarray) -> np.ndarray:
        return complex_to_real(self._check_external(vectors))

    def random_vector(self, rng: np.random.Generator) -> np.ndarray:
        n = self.internal_dimension
        g = rng.standard_normal(n) / np.sqrt(n)
        if self.unitary_keys:
            f = np.fft.rfft(g)
            g = np.fft.irfft(f / np.abs(f), n=n)
        return g

    def bind(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        n = self.internal_dimension
        return np.fft.irfft(np.fft.rfft(a, axis=-1) * np.fft.rfft(b, axis=-1), n=n, axis=-1)

    def unbind(self, bound: np.ndarray, key: np.ndarray) -> np.ndarray:
        n = self.internal_dimension
        return np.fft.irfft(np.fft.rfft(bound, axis=-1) * np.conj(np.fft.rfft(key, axis=-1)), n=n, axis=-1)

    def inner(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.sum(np.asarray(a) * np.asarray(b), axis=-1)
