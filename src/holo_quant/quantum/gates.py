"""Single-qubit gates available to Alice: I, X, Y, Z, H, RX(theta), RY(theta), RZ(theta)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .linalg import CDTYPE, I2, SX, SY, SZ

HADAMARD = ((SX + SZ) / np.sqrt(2.0)).astype(CDTYPE)
HADAMARD.setflags(write=False)

FIXED_GATES: dict[str, np.ndarray] = {"I": I2, "X": SX, "Y": SY, "Z": SZ, "H": HADAMARD}
ROTATION_GENERATORS: dict[str, np.ndarray] = {"RX": SX, "RY": SY, "RZ": SZ}
GATE_NAMES: tuple[str, ...] = tuple(FIXED_GATES) + tuple(ROTATION_GENERATORS)


def rotation(generator: np.ndarray, theta) -> np.ndarray:
    """exp(-i theta G / 2) = cos(theta/2) I - i sin(theta/2) G for a Pauli G.

    ``theta`` may be an array: the result then has shape theta.shape + (2, 2).
    """
    theta = np.asarray(theta, dtype=float)
    c = np.cos(theta / 2.0)[..., None, None]
    s = np.sin(theta / 2.0)[..., None, None]
    return (c * I2 - 1j * s * generator).astype(CDTYPE)


def rx(theta) -> np.ndarray:
    return rotation(SX, theta)


def ry(theta) -> np.ndarray:
    return rotation(SY, theta)


def rz(theta) -> np.ndarray:
    return rotation(SZ, theta)


def gate(name: str, theta: float = 0.0) -> np.ndarray:
    key = name.upper()
    if key in FIXED_GATES:
        return FIXED_GATES[key].copy()
    if key in ROTATION_GENERATORS:
        return rotation(ROTATION_GENERATORS[key], theta)
    raise ValueError(f"unknown gate {name!r}; available: {GATE_NAMES}")


@dataclass(frozen=True)
class UnitarySpec:
    """Hashable description of one of Alice's local unitaries."""

    name: str
    theta: float = 0.0

    def __post_init__(self) -> None:
        key = str(self.name).upper()
        if key not in GATE_NAMES:
            raise ValueError(f"unknown gate {self.name!r}; available: {GATE_NAMES}")
        object.__setattr__(self, "name", key)
        object.__setattr__(self, "theta", float(self.theta))
        if key in FIXED_GATES and self.theta != 0.0:
            raise ValueError(f"gate {key} takes no angle")

    @property
    def label(self) -> str:
        return self.name if self.name in FIXED_GATES else f"{self.name}({self.theta:.6f})"

    def matrix(self) -> np.ndarray:
        return gate(self.name, self.theta)


def haar_unitary(rng: np.random.Generator, dim: int = 2) -> np.ndarray:
    """Haar-random unitary (QR of a complex Ginibre matrix with phase correction)."""
    z = (rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))) / np.sqrt(2.0)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return (q * (d / np.abs(d))[None, :]).astype(CDTYPE)
