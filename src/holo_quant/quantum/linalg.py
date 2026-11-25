"""Low-level linear algebra for one- and two-qubit density matrices (NumPy only).

Conventions
-----------
* Pair Hilbert space H_A (x) H_B; qubit 0 = Alice (A), qubit 1 = Bob (B).
* Basis order |ab> = |00>, |01>, |10>, |11> (a is the most significant index).
* Every function broadcasts over leading batch dimensions: (..., 2, 2) and (..., 4, 4).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

ATOL = 1e-10
RTOL = 1e-8
CDTYPE = np.complex128

I2 = np.eye(2, dtype=CDTYPE)
SX = np.array([[0, 1], [1, 0]], dtype=CDTYPE)
SY = np.array([[0, -1j], [1j, 0]], dtype=CDTYPE)
SZ = np.array([[1, 0], [0, -1]], dtype=CDTYPE)
PAULIS: tuple[np.ndarray, np.ndarray, np.ndarray] = (SX, SY, SZ)
for _m in (I2, SX, SY, SZ):
    _m.setflags(write=False)


class PhysicalityError(ValueError):
    """A matrix that should be a physical state / probability vector is not."""


def dagger(m: np.ndarray) -> np.ndarray:
    return np.conj(np.swapaxes(m, -1, -2))


def kron2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Batched Kronecker product of the last two axes."""
    a = np.asarray(a)
    b = np.asarray(b)
    out = np.einsum("...ij,...kl->...ikjl", a, b)
    return out.reshape(out.shape[:-4] + (a.shape[-2] * b.shape[-2], a.shape[-1] * b.shape[-1]))


def embed(op: np.ndarray, qubit: int) -> np.ndarray:
    """Lift a single-qubit operator to the pair: qubit 0 -> op (x) I, qubit 1 -> I (x) op."""
    if qubit == 0:
        return kron2(op, I2)
    if qubit == 1:
        return kron2(I2, op)
    raise ValueError(f"qubit must be 0 (Alice) or 1 (Bob), got {qubit!r}")


def partial_trace(rho: np.ndarray, keep: int) -> np.ndarray:
    """Reduced state of qubit ``keep`` (0 = A, 1 = B) of a (..., 4, 4) two-qubit matrix."""
    rho = np.asarray(rho)
    if rho.shape[-2:] != (4, 4):
        raise ValueError(f"partial_trace expects (..., 4, 4), got {rho.shape}")
    r = rho.reshape(rho.shape[:-2] + (2, 2, 2, 2))  # [a, b, a', b']
    if keep == 0:
        return np.einsum("...ibjb->...ij", r)
    if keep == 1:
        return np.einsum("...aiaj->...ij", r)
    raise ValueError(f"keep must be 0 or 1, got {keep!r}")


def conjugate(rho: np.ndarray, u: np.ndarray) -> np.ndarray:
    """U rho U^dagger (broadcasting)."""
    return u @ rho @ dagger(u)


def apply_kraus(rho: np.ndarray, kraus: Sequence[np.ndarray]) -> np.ndarray:
    out = None
    for k in kraus:
        term = k @ rho @ dagger(k)
        out = term if out is None else out + term
    if out is None:
        raise ValueError("empty Kraus list")
    return out


def trace(m: np.ndarray) -> np.ndarray:
    return np.trace(m, axis1=-2, axis2=-1)


def expectation(rho: np.ndarray, op: np.ndarray) -> np.ndarray:
    """Re Tr(op rho), broadcasting over batch dimensions."""
    return np.real(np.einsum("...ij,...ji->...", op, rho))


def purity(rho: np.ndarray) -> np.ndarray:
    return np.real(np.einsum("...ij,...ji->...", rho, rho))


def is_hermitian(m: np.ndarray, atol: float = ATOL) -> bool:
    return bool(np.allclose(m, dagger(m), atol=atol, rtol=0.0))


def is_unitary(u: np.ndarray, atol: float = ATOL) -> bool:
    u = np.asarray(u)
    eye = np.eye(u.shape[-1])
    return bool(np.allclose(dagger(u) @ u, eye, atol=atol, rtol=0.0))


def check_density_matrix(rho: np.ndarray, atol: float = ATOL, name: str = "rho") -> None:
    """Raise PhysicalityError unless rho is Hermitian, unit-trace and positive semidefinite."""
    rho = np.asarray(rho)
    if rho.ndim < 2 or rho.shape[-1] != rho.shape[-2]:
        raise PhysicalityError(f"{name}: not a square matrix, shape {rho.shape}")
    if not np.all(np.isfinite(rho)):
        raise PhysicalityError(f"{name}: contains non-finite entries")
    if not is_hermitian(rho, atol):
        raise PhysicalityError(f"{name}: not Hermitian")
    tr = trace(rho)
    if not np.allclose(tr, 1.0, atol=atol, rtol=0.0):
        raise PhysicalityError(f"{name}: trace {tr} != 1")
    eig = np.linalg.eigvalsh(0.5 * (rho + dagger(rho)))
    if float(np.min(eig)) < -atol:
        raise PhysicalityError(f"{name}: negative eigenvalue {float(np.min(eig)):.3e}")


def bloch_vector(rho2: np.ndarray) -> np.ndarray:
    """(<X>, <Y>, <Z>) of a (..., 2, 2) single-qubit state."""
    return np.stack([expectation(rho2, p) for p in PAULIS], axis=-1)


def state_from_bloch(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    return 0.5 * (I2 + r[..., 0, None, None] * SX + r[..., 1, None, None] * SY + r[..., 2, None, None] * SZ)


def trace_distance(r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    d = np.asarray(r1) - np.asarray(r2)
    eig = np.linalg.eigvalsh(0.5 * (d + dagger(d)))
    return 0.5 * np.sum(np.abs(eig), axis=-1)


def so3_from_su2(u: np.ndarray) -> np.ndarray:
    """Rotation R with U sigma_j U^dagger = sum_i R_ij sigma_i (global phase ignored)."""
    u = np.asarray(u, dtype=CDTYPE)
    r = np.empty((3, 3))
    for i, si in enumerate(PAULIS):
        for j, sj in enumerate(PAULIS):
            r[i, j] = 0.5 * np.real(np.trace(si @ u @ sj @ dagger(u)))
    return r


def correlation_tensor(rho4: np.ndarray) -> np.ndarray:
    """T_ij = Tr[(sigma_i (x) sigma_j) rho] for a two-qubit state."""
    return np.array([[float(expectation(rho4, kron2(si, sj))) for sj in PAULIS] for si in PAULIS])


def kraus_completeness_error(kraus: Sequence[np.ndarray]) -> float:
    s = sum(dagger(k) @ k for k in kraus)
    return float(np.max(np.abs(s - np.eye(s.shape[-1]))))
