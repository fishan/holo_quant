"""Single-qubit noise channels in Kraus form. All are CPTP: sum_k K^dagger K = I."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ..config import SideNoise
from .gates import rz
from .linalg import ATOL, CDTYPE, I2, SX, SY, SZ, kraus_completeness_error

Kraus = list[np.ndarray]


def _check(name: str, p: float) -> float:
    p = float(p)
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"{name} parameter must lie in [0, 1], got {p}")
    return p


def identity_channel() -> Kraus:
    return [I2.copy()]


def depolarizing(p: float) -> Kraus:
    """rho -> (1 - p) rho + p I/2 (Bloch vector shrinks by 1 - p)."""
    p = _check("depolarizing", p)
    return [
        math.sqrt(1.0 - 0.75 * p) * I2,
        math.sqrt(p / 4.0) * SX,
        math.sqrt(p / 4.0) * SY,
        math.sqrt(p / 4.0) * SZ,
    ]


def dephasing(p: float) -> Kraus:
    """Off-diagonal elements multiplied by (1 - p); populations untouched."""
    p = _check("dephasing", p)
    return [math.sqrt(1.0 - p / 2.0) * I2, math.sqrt(p / 2.0) * SZ]


def amplitude_damping(gamma: float) -> Kraus:
    gamma = _check("amplitude_damping", gamma)
    k0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]], dtype=CDTYPE)
    k1 = np.array([[0.0, math.sqrt(gamma)], [0.0, 0.0]], dtype=CDTYPE)
    return [k0, k1]


def bit_flip(p: float) -> Kraus:
    p = _check("bit_flip", p)
    return [math.sqrt(1.0 - p) * I2, math.sqrt(p) * SX]


def compose(*channels: Sequence[np.ndarray]) -> Kraus:
    """Channel applying ``channels[0]`` first, then ``channels[1]``, ..."""
    result: Kraus = [I2.copy()]
    for ch in channels:
        result = [np.asarray(k, dtype=CDTYPE) @ r for k in ch for r in result]
    return result


def phase_sigma_to_dephasing(sigma: float) -> float:
    """Averaging Rz(phi), phi ~ N(0, sigma^2), equals dephasing with p = 1 - exp(-sigma^2/2)."""
    return 1.0 - math.exp(-0.5 * float(sigma) ** 2)


def dephasing_to_phase_sigma(p: float) -> float:
    p = _check("dephasing", p)
    if p >= 1.0:
        raise ValueError("complete dephasing corresponds to infinite sigma")
    return math.sqrt(-2.0 * math.log(1.0 - p))


def random_phase_unitaries(angles: np.ndarray) -> np.ndarray:
    return rz(np.asarray(angles, dtype=float))


def side_channel(noise: SideNoise, *, average_phase_noise: bool = False) -> Kraus | None:
    """Static channel of one side (None when noiseless).

    Order: amplitude damping -> dephasing -> depolarizing [-> averaged per-pair phase noise].
    The engines apply the per-pair random phase separately (after this channel); theory
    uses ``average_phase_noise=True`` to get the same ensemble-averaged channel.
    """
    parts: list[Kraus] = []
    if noise.amplitude_damping > 0:
        parts.append(amplitude_damping(noise.amplitude_damping))
    if noise.dephasing > 0:
        parts.append(dephasing(noise.dephasing))
    if noise.depolarizing > 0:
        parts.append(depolarizing(noise.depolarizing))
    if average_phase_noise and noise.phase_sigma > 0:
        parts.append(dephasing(phase_sigma_to_dephasing(noise.phase_sigma)))
    if not parts:
        return None
    return compose(*parts)


def is_cptp(kraus: Sequence[np.ndarray], atol: float = ATOL) -> bool:
    return kraus_completeness_error(kraus) <= atol
