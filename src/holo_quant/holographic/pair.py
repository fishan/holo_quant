"""Two competing, independent HoloCubes and their differential response DeltaR = R0 - R1.

Both cubes are built from the same configuration (same backend, hyperparameters and key) and
differ only in their training data; both receive exactly the same queries.
Convention: DeltaR > 0 means "cube 0 resonates more" -> predicted class 0.
"""
from __future__ import annotations

import copy
from typing import Sequence

import numpy as np

from ..config import HolographicConfig
from .holo_cube import HoloCube, as_vectors
from .resonance import RESPONSES


class CubePair:
    def __init__(self, config: HolographicConfig | None = None) -> None:
        self.config = config or HolographicConfig()
        self.cube_0 = HoloCube(self.config, "cube_0")
        self.cube_1 = HoloCube(self.config, "cube_1")

    def fit(self, vectors_0, vectors_1) -> "CubePair":
        self.cube_0.reset()
        self.cube_1.reset()
        self.cube_0.train(vectors_0)
        self.cube_1.train(vectors_1)
        return self

    def responses(self, queries, metric: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        q = as_vectors(queries)
        return self.cube_0.responses(q, metric), self.cube_1.responses(q, metric)

    def delta(self, queries, metric: str | None = None) -> np.ndarray:
        r0, r1 = self.responses(queries, metric)
        return r0 - r1

    def delta_table(self, queries, metrics: Sequence[str] = RESPONSES) -> dict[str, np.ndarray]:
        """DeltaR for several metrics with one preparation of the queries per cube."""
        q = as_vectors(queries)
        t0, t1 = self.cube_0.response_table(q, metrics), self.cube_1.response_table(q, metrics)
        return {m: t0[m] - t1[m] for m in t0}

    def probability(self, queries, temperature: float = 1.0, metric: str | None = None) -> np.ndarray:
        """Soft response: P(class 0) = sigmoid(DeltaR / T)."""
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        return 1.0 / (1.0 + np.exp(-self.delta(queries, metric) / temperature))

    def predict(self, queries, metric: str | None = None) -> np.ndarray:
        return (self.delta(queries, metric) <= 0).astype(np.int8)

    def swapped(self) -> "CubePair":
        """Control: the same two memories with exchanged roles (DeltaR must change sign)."""
        out = copy.copy(self)
        out.cube_0, out.cube_1 = copy.deepcopy(self.cube_1), copy.deepcopy(self.cube_0)
        return out
