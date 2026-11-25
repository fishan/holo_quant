"""Spectral representation: H_k = A_k exp(i phi_k) of real sequences (orthonormal real FFT)."""
from __future__ import annotations

import numpy as np

PHASE_EPS = 1e-9


class FFTEncoder:
    def __init__(self, norm: str = "ortho") -> None:
        self.norm = norm

    def transform(self, vector: np.ndarray) -> np.ndarray:
        """rfft along the last axis (length W -> W // 2 + 1 complex coefficients)."""
        return np.fft.rfft(np.asarray(vector, dtype=float), axis=-1, norm=self.norm)

    @staticmethod
    def magnitude(spectrum: np.ndarray) -> np.ndarray:
        return np.abs(spectrum)

    @staticmethod
    def phase(spectrum: np.ndarray, eps: float = PHASE_EPS) -> np.ndarray:
        """Phase angle; 0 where the coefficient vanishes (phase undefined)."""
        return np.where(np.abs(spectrum) > eps, np.angle(spectrum), 0.0)
