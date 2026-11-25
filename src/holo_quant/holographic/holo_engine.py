"""HoloEngine: the holographic primitives of the specification (encode, bind, correlate, energy)
as a thin facade over an exchangeable ``HoloBackend``."""
from __future__ import annotations

import numpy as np

from ..config import HolographicConfig
from .backend import HoloBackend, make_backend


class HoloEngine:
    def __init__(self, dimension: int = 16_384, mode: str = "fhrr", backend: HoloBackend | None = None, **config_kwargs) -> None:
        if backend is None:
            backend = make_backend(HolographicConfig(dimension=dimension, backend=mode, **config_kwargs))
        if backend.dimension != dimension:
            raise ValueError("backend dimension does not match")
        self.backend = backend

    @classmethod
    def from_config(cls, config: HolographicConfig) -> "HoloEngine":
        return cls(config.dimension, backend=make_backend(config))

    @property
    def name(self) -> str:
        return self.backend.name

    @property
    def dimension(self) -> int:
        return self.backend.dimension

    @property
    def internal_dimension(self) -> int:
        return self.backend.internal_dimension

    def encode(self, vector: np.ndarray) -> np.ndarray:
        """External (encoder) vector(s) -> internal representation."""
        return self.backend.prepare(vector)

    def random_vector(self, rng: np.random.Generator) -> np.ndarray:
        return self.backend.random_vector(rng)

    def bind(self, vector_a: np.ndarray, vector_b: np.ndarray) -> np.ndarray:
        return self.backend.bind(vector_a, vector_b)

    def unbind(self, bound: np.ndarray, key: np.ndarray) -> np.ndarray:
        return self.backend.unbind(bound, key)

    def bundle(self, vectors: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        return self.backend.bundle(vectors, weights)

    def permute(self, vector: np.ndarray, k: int) -> np.ndarray:
        return self.backend.permute(vector, k)

    def inner(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return self.backend.inner(a, b)

    def norm(self, v: np.ndarray) -> np.ndarray:
        return self.backend.norm(v)

    def normalize(self, v: np.ndarray) -> np.ndarray:
        return self.backend.normalize(v)

    def correlate(self, query: np.ndarray, memory: np.ndarray) -> np.ndarray:
        """Cosine resonance Re<query, memory> / (|query| |memory|) (batched over queries)."""
        return self.backend.similarity(query, memory)

    @staticmethod
    def energy(response: np.ndarray) -> np.ndarray:
        """|response|^2 for scalars, squared norm for vectors."""
        r = np.asarray(response)
        return np.abs(r) ** 2 if r.ndim == 0 else np.sum(np.abs(r) ** 2, axis=-1)
