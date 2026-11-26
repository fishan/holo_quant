"""Quantum states on named subsystems: DensityMatrix (mixed, general) and StateVector (pure).

DensityMatrix is immutable: every operation returns a new object. Physicality (Hermitian,
unit trace, positive semidefinite) is checked on construction unless validate=False, and can be
inspected numerically with ``physicality()`` (used by the tests to separate numerical error from
modelling error).
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from . import linalg as la
from .space import Space, as_names, check_operator


class DensityMatrix:
    __slots__ = ("_m", "space")

    def __init__(self, matrix, space: Space, *, validate: bool = True, atol: float = la.ATOL) -> None:
        m = np.array(matrix, dtype=la.CDTYPE, copy=True)
        if m.shape != (space.dim, space.dim):
            raise ValueError(f"matrix of shape {m.shape} does not fit {space} (dim {space.dim})")
        if validate:
            la.check_density(m, atol)
        m.setflags(write=False)
        self._m = m
        self.space = space

    # ------------------------------------------------------------------ constructors
    @classmethod
    def pure(cls, psi, space: Space, *, atol: float = la.ATOL) -> "DensityMatrix":
        psi = np.asarray(psi, dtype=la.CDTYPE).reshape(-1)
        norm = float(np.vdot(psi, psi).real)
        if abs(norm - 1.0) > atol:
            raise la.PhysicalityError(f"state vector is not normalised (|psi|^2 = {norm})")
        return cls(np.outer(psi, psi.conj()), space, atol=atol)

    @classmethod
    def maximally_mixed(cls, space: Space) -> "DensityMatrix":
        return cls(np.eye(space.dim) / space.dim, space)

    # ------------------------------------------------------------------ access
    @property
    def matrix(self) -> np.ndarray:
        return self._m

    def __repr__(self) -> str:
        return f"DensityMatrix({self.space})"

    def physicality(self) -> dict[str, float]:
        return la.physicality(self._m)

    def validate(self, atol: float = la.ATOL) -> "DensityMatrix":
        la.check_density(self._m, atol)
        return self

    # ------------------------------------------------------------------ structure
    def tensor(self, other: "DensityMatrix") -> "DensityMatrix":
        return DensityMatrix(np.kron(self._m, other._m), self.space + other.space, validate=False)

    def ptrace(self, keep) -> "DensityMatrix":
        """Reduced state on ``keep`` (order as given); everything else is traced out."""
        m, sub = la.ptrace(self._m, self.space, keep)
        return DensityMatrix(m, sub, validate=False)

    def reduced(self, *names: str) -> "DensityMatrix":
        return self.ptrace(names)

    def permute(self, order) -> "DensityMatrix":
        m, sub = la.permute(self._m, self.space, order)
        return DensityMatrix(m, sub, validate=False)

    def rename(self, mapping: dict[str, str]) -> "DensityMatrix":
        return DensityMatrix(self._m, self.space.rename(mapping), validate=False)

    def partial_transpose(self, on) -> np.ndarray:
        return la.partial_transpose(self._m, self.space, on)

    # ------------------------------------------------------------------ operations
    def apply_unitary(self, u, on) -> "DensityMatrix":
        u = np.asarray(u, dtype=la.CDTYPE)
        check_operator(u, self.space.dims_of(on), "unitary")
        m, _ = la.apply_kraus(self._m, self.space, [u], on)
        return DensityMatrix(m, self.space, validate=False)

    def apply_kraus(self, kraus: Sequence[np.ndarray], on, out_dim: int | None = None) -> "DensityMatrix":
        out_dims = None if out_dim is None else (int(out_dim),)
        m, sp = la.apply_kraus(self._m, self.space, kraus, on, out_dims)
        return DensityMatrix(m, sp, validate=False)

    def apply_channel(self, channel, on) -> "DensityMatrix":
        """``channel``: qhkc_sim.channels.Channel (anything with .kraus, .d_in, .d_out)."""
        names = as_names(on)
        if channel.d_in != int(np.prod(self.space.dims_of(names))):
            raise ValueError(f"channel input dimension {channel.d_in} does not match subsystems {names}")
        out = None if channel.d_out == channel.d_in else channel.d_out
        return self.apply_kraus(channel.kraus, names, out)

    def apply_superoperator(self, s: np.ndarray, on=None) -> "DensityMatrix":
        """Row-major superoperator on all subsystems (on=None) or on a subset (via its Kraus form)."""
        if on is None or as_names(on) == self.space.names:
            v = np.asarray(s, dtype=la.CDTYPE) @ self._m.reshape(-1)
            return DensityMatrix(v.reshape(self._m.shape), self.space, validate=False)
        from .channels import Channel

        d = int(np.prod(self.space.dims_of(on)))
        return self.apply_channel(Channel.from_superoperator(s, d, d), on)

    def scaled(self, c: float) -> "DensityMatrix":
        """c * rho (unnormalised branch of an instrument; not validated)."""
        return DensityMatrix(c * self._m, self.space, validate=False)

    def normalized(self) -> "DensityMatrix":
        tr = float(np.trace(self._m).real)
        if tr <= 0:
            raise la.PhysicalityError("cannot normalise a state of zero trace")
        return DensityMatrix(self._m / tr, self.space, validate=False)

    # ------------------------------------------------------------------ numbers
    def trace(self) -> float:
        return float(np.trace(self._m).real)

    def expectation(self, op, on=None) -> float:
        """Re Tr[(op on ``on``) rho]."""
        if on is None:
            return float(np.real(np.trace(np.asarray(op) @ self._m)))
        red = self.ptrace(on)
        return float(np.real(np.trace(np.asarray(op, dtype=la.CDTYPE) @ red._m)))

    def probabilities(self, effects: Iterable[np.ndarray], on=None) -> np.ndarray:
        red = self if on is None else self.ptrace(on)
        return np.array([float(np.real(np.trace(np.asarray(e) @ red._m))) for e in effects])

    def eigenvalues(self) -> np.ndarray:
        return np.linalg.eigvalsh(0.5 * (self._m + la.dagger(self._m)))

    def purity(self) -> float:
        return float(np.real(np.trace(self._m @ self._m)))

    def entropy(self, base: float = 2.0) -> float:
        """von Neumann entropy -Tr rho log rho."""
        w = np.clip(self.eigenvalues(), 0.0, None)
        w = w[w > 1e-15]
        return float(-np.sum(w * np.log(w)) / np.log(base))


class StateVector:
    """Pure state |psi> on a Space (closed-system evolution without D^2 cost)."""

    __slots__ = ("_v", "space")

    def __init__(self, psi, space: Space, *, atol: float = la.ATOL) -> None:
        v = np.array(psi, dtype=la.CDTYPE, copy=True).reshape(-1)
        if v.shape != (space.dim,):
            raise ValueError(f"vector of length {v.size} does not fit {space}")
        if abs(float(np.vdot(v, v).real) - 1.0) > atol:
            raise la.PhysicalityError("state vector is not normalised")
        v.setflags(write=False)
        self._v, self.space = v, space

    @property
    def vector(self) -> np.ndarray:
        return self._v

    def to_density(self) -> DensityMatrix:
        return DensityMatrix(np.outer(self._v, self._v.conj()), self.space, validate=False)

    def apply_unitary(self, u, on) -> "StateVector":
        check_operator(u, self.space.dims_of(on), "unitary")
        return StateVector(la.apply_vector(self._v, self.space, u, on), self.space)

    def expectation(self, op, on) -> float:
        w = la.apply_vector(self._v, self.space, op, on)
        return float(np.real(np.vdot(self._v, w)))

    def tensor(self, other: "StateVector") -> "StateVector":
        return StateVector(np.kron(self._v, other._v), self.space + other.space)
