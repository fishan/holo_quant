"""Standard operators.

Qubit convention (as v1): Z = diag(1, -1), |0> <-> Z = +1. For dissipative dynamics |0> is the
ground state and |1> the excited state: sigma_minus = |0><1| (as the amplitude-damping Kraus operator
of v1), sigma_plus = |1><0|; excited population = rho_11.
Bosonic mode truncated at n_max photons: a|n> = sqrt(n)|n-1>, dimension n_max + 1.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from .linalg import CDTYPE

I2 = np.eye(2, dtype=CDTYPE)
X = np.array([[0, 1], [1, 0]], dtype=CDTYPE)
Y = np.array([[0, -1j], [1j, 0]], dtype=CDTYPE)
Z = np.array([[1, 0], [0, -1]], dtype=CDTYPE)
SIGMA_MINUS = np.array([[0, 1], [0, 0]], dtype=CDTYPE)      # |0><1|: lowers |1> (excited) -> |0> (ground)
SIGMA_PLUS = SIGMA_MINUS.conj().T.copy()                     # |1><0|
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}
for _m in (I2, X, Y, Z, SIGMA_MINUS, SIGMA_PLUS):
    _m.setflags(write=False)


def axis_vector(axis) -> np.ndarray:
    """'x' / 'y' / 'z' (optionally signed, e.g. '-x') or a 3-vector -> unit 3-vector."""
    if isinstance(axis, str):
        s = axis.strip().lower()
        sign = -1.0 if s.startswith("-") else 1.0
        s = s.lstrip("+-")
        base = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
        if s not in base:
            raise ValueError(f"unknown axis {axis!r}")
        return sign * np.array(base[s])
    v = np.asarray(axis, dtype=float).reshape(3)
    norm = np.linalg.norm(v)
    if norm == 0:
        raise ValueError("axis vector must be non-zero")
    return v / norm


def pauli_vector(axis) -> np.ndarray:
    """n . sigma for a unit vector n."""
    n = axis_vector(axis)
    return n[0] * X + n[1] * Y + n[2] * Z


def rotation(axis, theta: float) -> np.ndarray:
    """exp(-i theta n.sigma / 2): rotation of the Bloch vector by theta about n."""
    return np.cos(theta / 2) * I2 - 1j * np.sin(theta / 2) * pauli_vector(axis)


def projector(v) -> np.ndarray:
    v = np.asarray(v, dtype=CDTYPE).reshape(-1)
    v = v / np.linalg.norm(v)
    return np.outer(v, v.conj())


def swap(d: int) -> np.ndarray:
    """SWAP on C^d (x) C^d: |i j> -> |j i>."""
    s = np.zeros((d * d, d * d), dtype=CDTYPE)
    for i in range(d):
        for j in range(d):
            s[j * d + i, i * d + j] = 1.0
    return s


def destroy(n_max: int) -> np.ndarray:
    """Annihilation operator of a mode truncated at n_max photons (dimension n_max + 1)."""
    if n_max < 1:
        raise ValueError("n_max must be >= 1")
    return np.diag(np.sqrt(np.arange(1, n_max + 1)), k=1).astype(CDTYPE)


def number(n_max: int) -> np.ndarray:
    return np.diag(np.arange(n_max + 1)).astype(CDTYPE)


def unitary_from_hamiltonian(h: np.ndarray, t: float) -> np.ndarray:
    return expm(-1j * np.asarray(h, dtype=CDTYPE) * float(t))
