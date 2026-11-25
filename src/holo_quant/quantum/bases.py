"""Projective qubit measurement bases defined by a Bloch direction n.

Pi_0 = (I + n.sigma)/2  (outcome 0 <-> eigenvalue +1),  Pi_1 = (I - n.sigma)/2.
Presets: X, Y, Z. Arbitrary directions (e.g. the XZ-plane angles of a CHSH test) via ``xz``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .gates import ry, rz
from .linalg import CDTYPE, I2, PAULIS, dagger

PRESET_DIRECTIONS: dict[str, tuple[float, float, float]] = {
    "X": (1.0, 0.0, 0.0),
    "Y": (0.0, 1.0, 0.0),
    "Z": (0.0, 0.0, 1.0),
}


@dataclass(frozen=True)
class MeasurementBasis:
    name: str
    bloch: tuple[float, float, float]

    def __post_init__(self) -> None:
        v = np.asarray(self.bloch, dtype=float).reshape(-1)
        if v.shape != (3,) or not np.all(np.isfinite(v)):
            raise ValueError(f"Bloch direction must be 3 finite numbers, got {self.bloch!r}")
        norm = float(np.linalg.norm(v))
        if abs(norm - 1.0) > 1e-9:
            raise ValueError(f"Bloch direction must be a unit vector, |n| = {norm}")
        object.__setattr__(self, "bloch", tuple(float(x) for x in v / norm))
        object.__setattr__(self, "name", str(self.name))

    @property
    def vector(self) -> np.ndarray:
        return np.array(self.bloch)

    def observable(self) -> np.ndarray:
        return sum(n * p for n, p in zip(self.bloch, PAULIS)).astype(CDTYPE)

    def projectors(self) -> tuple[np.ndarray, np.ndarray]:
        obs = self.observable()
        return (0.5 * (I2 + obs), 0.5 * (I2 - obs))

    def projector_stack(self) -> np.ndarray:
        """(2, 2, 2) array: [outcome, row, col]."""
        return np.stack(self.projectors())

    def rotation_to_z(self) -> np.ndarray:
        """Unitary U with U (n.sigma) U^dagger = Z: measuring n == applying U then measuring Z."""
        nx, ny, nz = self.bloch
        theta = math.acos(max(-1.0, min(1.0, nz)))
        phi = math.atan2(ny, nx)
        return ry(-theta) @ rz(-phi)

    def eigenstates(self) -> tuple[np.ndarray, np.ndarray]:
        """(|psi_0>, |psi_1>) with n.sigma |psi_0> = +|psi_0>, n.sigma |psi_1> = -|psi_1>."""
        ud = dagger(self.rotation_to_z())
        return ud[:, 0].copy(), ud[:, 1].copy()

    @classmethod
    def preset(cls, name: str) -> "MeasurementBasis":
        key = name.upper()
        if key not in PRESET_DIRECTIONS:
            raise ValueError(f"unknown preset basis {name!r}; available: {tuple(PRESET_DIRECTIONS)}")
        return cls(key, PRESET_DIRECTIONS[key])

    @classmethod
    def xz(cls, theta: float, name: str | None = None) -> "MeasurementBasis":
        """Direction (sin theta, 0, cos theta) in the XZ plane (theta = 0 -> Z, pi/2 -> X)."""
        return cls(name or f"XZ({theta:.6f})", (math.sin(theta), 0.0, math.cos(theta)))

    @classmethod
    def from_bloch(cls, direction, name: str) -> "MeasurementBasis":
        v = np.asarray(direction, dtype=float)
        return cls(name, tuple(v / np.linalg.norm(v)))


def get_basis(spec: "str | MeasurementBasis") -> MeasurementBasis:
    if isinstance(spec, MeasurementBasis):
        return spec
    return MeasurementBasis.preset(spec)


def get_projectors(spec: "str | MeasurementBasis") -> tuple[np.ndarray, np.ndarray]:
    return get_basis(spec).projectors()


def get_unitary(spec: "str | MeasurementBasis") -> np.ndarray:
    return get_basis(spec).rotation_to_z()
