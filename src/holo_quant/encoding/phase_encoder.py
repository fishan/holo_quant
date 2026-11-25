"""Phase representation: unit phasors exp(i phi)."""
from __future__ import annotations

import numpy as np

from .fft_encoder import PHASE_EPS


class PhaseEncoder:
    def __init__(self, eps: float = PHASE_EPS) -> None:
        self.eps = eps

    def encode(self, phase: np.ndarray, magnitude: np.ndarray | None = None) -> np.ndarray:
        """exp(i phase); entries whose magnitude vanishes (undefined phase) are set to 0."""
        z = np.exp(1j * np.asarray(phase, dtype=float))
        if magnitude is not None:
            z = np.where(np.asarray(magnitude) > self.eps, z, 0.0)
        return z

    @staticmethod
    def normalize(vector: np.ndarray, axis: int = -1) -> np.ndarray:
        norm = np.linalg.norm(vector, axis=axis, keepdims=True)
        return np.where(norm > 0, vector / np.where(norm > 0, norm, 1.0), 0.0)
