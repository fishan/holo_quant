"""Holographic primitives behind one exchangeable interface.

A backend maps the encoder's complex vectors (``dimension``) into its own internal space
(``internal_dimension``) and provides binding, unbinding, bundling, permutation and inner
products there. HoloEngine and HoloCube use nothing else, so the native FHRR backend, the
classical real-valued HRR and the Vectron engine are interchangeable without touching the
quantum core or the encoder.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class HoloBackend(Protocol):
    name: str
    dimension: int            # external (encoded) dimension
    internal_dimension: int

    def prepare(self, vectors: np.ndarray) -> np.ndarray: ...

    def random_vector(self, rng: np.random.Generator) -> np.ndarray: ...

    def bind(self, a: np.ndarray, b: np.ndarray) -> np.ndarray: ...

    def unbind(self, bound: np.ndarray, key: np.ndarray) -> np.ndarray: ...

    def bundle(self, vectors: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray: ...

    def permute(self, v: np.ndarray, k: int) -> np.ndarray: ...

    def inner(self, a: np.ndarray, b: np.ndarray) -> np.ndarray: ...

    def similarity(self, a: np.ndarray, b: np.ndarray) -> np.ndarray: ...


class BackendBase:
    """Generic operations shared by all backends (everything batched over leading axes)."""

    name = "base"
    dimension: int
    internal_dimension: int

    def _check_external(self, vectors: np.ndarray) -> np.ndarray:
        v = np.asarray(vectors)
        if v.shape[-1] != self.dimension:
            raise ValueError(f"expected vectors of dimension {self.dimension}, got {v.shape[-1]}")
        return v

    def bundle(self, vectors: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        v = np.asarray(vectors)
        if weights is None:
            return v.sum(axis=0)
        return np.tensordot(np.asarray(weights, dtype=float), v, axes=(0, 0))

    def permute(self, v: np.ndarray, k: int) -> np.ndarray:
        return np.roll(v, int(k), axis=-1)

    def norm(self, v: np.ndarray) -> np.ndarray:
        return np.sqrt(np.real(self.inner(v, v)))

    def similarity(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        denom = self.norm(a) * self.norm(b)
        return np.real(self.inner(a, b)) / np.where(denom > 0, denom, 1.0)

    def normalize(self, v: np.ndarray) -> np.ndarray:
        n = self.norm(v)
        return v / np.where(n > 0, n, 1.0)[..., None]


def complex_to_real(vectors: np.ndarray) -> np.ndarray:
    """[Re, Im] concatenation: real inner products equal Re of the complex ones."""
    v = np.asarray(vectors)
    return np.concatenate([v.real, v.imag], axis=-1).astype(np.float64)


def make_backend(config) -> HoloBackend:
    """Build the backend named in a ``HolographicConfig``."""
    if config.backend == "fhrr":
        from .fhrr import FHRRBackend

        return FHRRBackend(config.dimension)
    if config.backend == "hrr":
        from .hrr import HRRBackend

        return HRRBackend(config.dimension, unitary_keys=config.hrr_unitary_keys)
    if config.backend == "vectron":
        from .vectron import VectronBackend

        return VectronBackend(config.dimension, source=config.vectron_source, path=config.vectron_path)
    raise ValueError(f"unknown backend {config.backend!r}")
