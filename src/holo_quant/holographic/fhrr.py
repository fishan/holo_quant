"""Native "hybrid HRR + FFT + phase" backend: Fourier Holographic Reduced Representations.

FHRR is HRR computed in the Fourier domain: circular convolution becomes an element-wise
product of complex spectra, and with unit-phasor keys binding is a pure phase rotation, so
unbinding (multiplication by the conjugate key) is exact. It works directly on the encoder's
complex vectors (no conversion).
"""
from __future__ import annotations

import numpy as np

from .backend import BackendBase


class FHRRBackend(BackendBase):
    name = "fhrr"

    def __init__(self, dimension: int) -> None:
        self.dimension = self.internal_dimension = int(dimension)

    def prepare(self, vectors: np.ndarray) -> np.ndarray:
        return self._check_external(vectors).astype(np.complex128)

    def random_vector(self, rng: np.random.Generator) -> np.ndarray:
        return np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, self.internal_dimension))

    def bind(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.asarray(a) * np.asarray(b)

    def unbind(self, bound: np.ndarray, key: np.ndarray) -> np.ndarray:
        key = np.asarray(key)
        mag2 = np.abs(key) ** 2
        return np.asarray(bound) * np.conj(key) / np.where(mag2 > 0, mag2, 1.0)

    def inner(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """<a, b> = sum a * conj(b) over the last axis (complex)."""
        return np.sum(np.asarray(a) * np.conj(np.asarray(b)), axis=-1)
