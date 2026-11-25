"""Two-qubit quantum state (density matrix), optionally batched as (n, 4, 4)."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .bases import MeasurementBasis
from .linalg import (
    ATOL,
    CDTYPE,
    apply_kraus,
    check_density_matrix,
    conjugate,
    embed,
    expectation,
    kron2,
    partial_trace,
    purity,
)


class QuantumState:
    """Density matrix of an Alice-Bob pair. Operations return new objects (no mutation)."""

    __slots__ = ("_rho",)

    def __init__(self, rho: np.ndarray, *, validate: bool = True, atol: float = ATOL) -> None:
        rho = np.asarray(rho, dtype=CDTYPE)
        if rho.shape[-2:] != (4, 4):
            raise ValueError(f"QuantumState describes a two-qubit pair: expected (..., 4, 4), got {rho.shape}")
        if validate:
            check_density_matrix(rho, atol)
        self._rho = rho

    @property
    def rho(self) -> np.ndarray:
        return self._rho

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self._rho.shape[:-2]

    @classmethod
    def from_statevector(cls, psi: np.ndarray, *, atol: float = ATOL) -> "QuantumState":
        psi = np.asarray(psi, dtype=CDTYPE).reshape(-1)
        if psi.shape != (4,):
            raise ValueError("a two-qubit state vector has 4 amplitudes")
        norm = float(np.vdot(psi, psi).real)
        if abs(norm - 1.0) > atol:
            raise ValueError(f"state vector is not normalised (|psi|^2 = {norm})")
        return cls(np.outer(psi, psi.conj()), atol=atol)

    def broadcast(self, count: int) -> "QuantumState":
        return QuantumState(np.broadcast_to(self._rho, (int(count), 4, 4)), validate=False)

    def apply_local_unitary(self, u: np.ndarray, qubit: int) -> "QuantumState":
        """(U (x) I) rho (U (x) I)^dagger for qubit 0, (I (x) U) ... for qubit 1. U may be batched."""
        u = np.asarray(u, dtype=CDTYPE)
        if u.shape[-2:] != (2, 2):
            raise ValueError("a local unitary acts on one qubit: expected (..., 2, 2)")
        return QuantumState(conjugate(self._rho, embed(u, qubit)), validate=False)

    def apply_unitary(self, unitary: np.ndarray, subsystem: int) -> "QuantumState":
        """Alias with the naming of the original specification."""
        return self.apply_local_unitary(unitary, subsystem)

    def apply_local_channel(self, kraus: Sequence[np.ndarray], qubit: int) -> "QuantumState":
        k4 = [embed(np.asarray(k, dtype=CDTYPE), qubit) for k in kraus]
        return QuantumState(apply_kraus(self._rho, k4), validate=False)

    def reduced(self, keep: int) -> np.ndarray:
        """Reduced (..., 2, 2) density matrix of qubit ``keep`` (0 = Alice, 1 = Bob)."""
        return partial_trace(self._rho, keep)

    def joint_probabilities(self, basis_a: MeasurementBasis, basis_b: MeasurementBasis) -> np.ndarray:
        """P(a, b) = Tr[(Pi_a (x) Pi_b) rho], shape (..., 2, 2)."""
        pa = basis_a.projectors()
        pb = basis_b.projectors()
        ops = np.array([[kron2(x, y) for y in pb] for x in pa])  # (2, 2, 4, 4)
        return np.real(np.einsum("abij,...ji->...ab", ops, self._rho))

    def expectation(self, op4: np.ndarray) -> np.ndarray:
        return expectation(self._rho, op4)

    def correlation(self, basis_a: MeasurementBasis, basis_b: MeasurementBasis) -> np.ndarray:
        """E(a, b) = <(n_a.sigma) (x) (n_b.sigma)>."""
        return expectation(self._rho, kron2(basis_a.observable(), basis_b.observable()))

    def purity(self) -> np.ndarray:
        return purity(self._rho)

    def validate(self, atol: float = ATOL) -> "QuantumState":
        check_density_matrix(self._rho, atol)
        return self

    def __repr__(self) -> str:
        return f"QuantumState(batch_shape={self.batch_shape})"
