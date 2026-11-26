"""Library of states with known analytic properties (used as control scenarios by the tests).

| state                           | definition                                        | known values                        |
|---------------------------------|---------------------------------------------------|-------------------------------------|
| bell(kind)                      | Phi+- = (|00> +- |11>)/sqrt2, Psi+- = (|01> +- |10>)/sqrt2 | CHSH_max 2 sqrt2, C = 1, S(rho_B) = 1 |
| werner(v, kind)                 | v |Bell><Bell| + (1 - v) I/4                     | CHSH_max = 2 sqrt2 v; entangled iff v > 1/3 |
| partially_entangled(alpha)      | cos a |00> + sin a |11>                           | C = |sin 2a|; S(rho_B) = h(cos^2 a)  |
| product / bloch / basis / ghz   |                                                   |                                     |
| random_pure / random_density    | Haar (normalised complex Gaussian) / Ginibre G G^+ / Tr | for property tests             |

References: Werner 1989; Wootters 1998; Horodecki 1995 (CHSH_max).
"""
from __future__ import annotations

import numpy as np

from .linalg import CDTYPE
from .operators import I2, X, Y, Z
from .space import Space, as_names
from .state import DensityMatrix, StateVector

_BELL = {
    "phi_plus": np.array([1, 0, 0, 1]) / np.sqrt(2),
    "phi_minus": np.array([1, 0, 0, -1]) / np.sqrt(2),
    "psi_plus": np.array([0, 1, 1, 0]) / np.sqrt(2),
    "psi_minus": np.array([0, 1, -1, 0]) / np.sqrt(2),
}


def _pair(names) -> Space:
    names = as_names(names)
    if len(names) != 2:
        raise ValueError("a pair needs two subsystem names")
    return Space.qubits(*names)


def bell_vector(kind: str = "phi_plus") -> np.ndarray:
    try:
        return _BELL[kind.lower()].astype(CDTYPE)
    except KeyError:
        raise ValueError(f"unknown Bell state {kind!r}; available: {tuple(_BELL)}") from None


def bell(kind: str = "phi_plus", names=("A", "B")) -> DensityMatrix:
    return DensityMatrix.pure(bell_vector(kind), _pair(names))


def werner(visibility: float, kind: str = "phi_plus", names=("A", "B")) -> DensityMatrix:
    v = float(visibility)
    if not 0.0 <= v <= 1.0:
        raise ValueError("visibility must lie in [0, 1]")
    psi = bell_vector(kind)
    return DensityMatrix(v * np.outer(psi, psi.conj()) + (1 - v) * np.eye(4) / 4, _pair(names))


def partially_entangled(alpha: float, names=("A", "B")) -> DensityMatrix:
    return DensityMatrix.pure(np.array([np.cos(alpha), 0, 0, np.sin(alpha)]), _pair(names))


def basis_state(space: Space, indices) -> DensityMatrix:
    idx = tuple(int(i) for i in indices)
    if len(idx) != space.n:
        raise ValueError("one index per subsystem is required")
    v = np.zeros(space.dims, dtype=CDTYPE)
    v[idx] = 1.0
    return DensityMatrix.pure(v.reshape(-1), space)


def bloch(r, name: str = "A") -> DensityMatrix:
    r = np.asarray(r, dtype=float).reshape(3)
    if np.linalg.norm(r) > 1 + 1e-12:
        raise ValueError("Bloch vector must have |r| <= 1")
    return DensityMatrix(0.5 * (I2 + r[0] * X + r[1] * Y + r[2] * Z), Space([(name, 2)]))


def product(*states: DensityMatrix) -> DensityMatrix:
    out = states[0]
    for s in states[1:]:
        out = out.tensor(s)
    return out


def ghz(names) -> DensityMatrix:
    names = as_names(names)
    sp = Space.qubits(*names)
    v = np.zeros(sp.dim, dtype=CDTYPE)
    v[0] = v[-1] = 1 / np.sqrt(2)
    return DensityMatrix.pure(v, sp)


def fock(name: str, n_max: int, n: int = 0) -> DensityMatrix:
    sp = Space([(name, n_max + 1)])
    return basis_state(sp, (n,))


def random_pure(space: Space, rng: np.random.Generator) -> StateVector:
    v = rng.normal(size=space.dim) + 1j * rng.normal(size=space.dim)
    return StateVector(v / np.linalg.norm(v), space)


def random_density(space: Space, rng: np.random.Generator, rank: int | None = None) -> DensityMatrix:
    k = space.dim if rank is None else int(rank)
    g = rng.normal(size=(space.dim, k)) + 1j * rng.normal(size=(space.dim, k))
    m = g @ g.conj().T
    return DensityMatrix(m / np.trace(m).real, space)
