"""Born-rule sampling helpers shared by Alice's and Bob's stations."""
from __future__ import annotations

import numpy as np

from .linalg import PhysicalityError


def normalize_probabilities(p: np.ndarray, atol: float = 1e-9) -> np.ndarray:
    """Check that p (..., k) is a probability vector up to rounding and renormalise it."""
    p = np.asarray(p, dtype=float)
    if not np.all(np.isfinite(p)):
        raise PhysicalityError("probabilities contain non-finite values")
    if np.any(p < -atol) or np.any(p > 1.0 + atol):
        raise PhysicalityError("probabilities outside [0, 1]")
    total = p.sum(axis=-1, keepdims=True)
    if np.any(np.abs(total - 1.0) > atol):
        raise PhysicalityError("probabilities do not sum to 1")
    p = np.clip(p, 0.0, 1.0)
    return p / p.sum(axis=-1, keepdims=True)


def sample_binary(probs: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Outcome 0 with probability probs[:, 0], given uniforms u in [0, 1)."""
    probs = np.asarray(probs, dtype=float)
    u = np.asarray(u, dtype=float)
    if probs.shape != u.shape + (2,):
        raise ValueError(f"probs shape {probs.shape} does not match uniforms {u.shape}")
    return (u >= probs[..., 0]).astype(np.int8)
