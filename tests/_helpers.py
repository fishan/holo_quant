"""Shared helpers for the test-suite."""
from __future__ import annotations

import numpy as np

from holo_quant.quantum import AliceCondition, MeasurementBasis

Z_TOL = 5.0  # statistical tolerance in standard deviations (false alarm ~ 6e-7 per comparison)


def within_sigma(observed: float, expected: float, n: int, kind: str = "frequency", z: float = Z_TOL) -> bool:
    if kind == "frequency":
        var = expected * (1.0 - expected)
    else:
        var = 1.0 - expected**2
    se = np.sqrt(max(var, 0.0) / n)
    return abs(observed - expected) <= z * se + 1e-9


def pauli_measurements() -> tuple[AliceCondition, ...]:
    return tuple(AliceCondition(f"M_{b}", basis=MeasurementBasis.preset(b)) for b in ("X", "Y", "Z"))


def random_density_matrix(rng: np.random.Generator, dim: int) -> np.ndarray:
    g = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    rho = g @ g.conj().T
    return rho / np.trace(rho)
