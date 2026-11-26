"""Tensor contractions on named subsystems (no D x D embedding of local operators).

A density matrix rho on Space(d_1, ..., d_n) is viewed as the tensor rho[i_1..i_n, j_1..j_n]
(ket axes 0..n-1, bra axes n..2n-1). An operator K (d_out x d_in, d_in = prod of the dims of the
subsystems ``on``, in the order of ``on``) acts by contraction on the corresponding axes:

    (K rho)  : contract K's input legs with the ket axes of ``on``;
    (rho K^+): contract conj(K)'s input legs with the bra axes of ``on``.

Partial trace (Nielsen & Chuang 2010, eq. 2.178): (Tr_X rho)_{y y'} = sum_x rho_{x y, x y'}.
"""
from __future__ import annotations

from math import prod
from typing import Sequence

import numpy as np

from .space import Space, as_names

CDTYPE = np.complex128
ATOL = 1e-10


class PhysicalityError(ValueError):
    """A matrix that must be a physical state (or a channel that must be CPTP) is not."""


def dagger(m: np.ndarray) -> np.ndarray:
    return np.conj(np.swapaxes(m, -1, -2))


def kron(*ops: np.ndarray) -> np.ndarray:
    out = np.array([[1.0 + 0j]])
    for op in ops:
        out = np.kron(out, np.asarray(op, dtype=CDTYPE))
    return out


def _contract(t: np.ndarray, op: np.ndarray, axes: Sequence[int], out_dims: Sequence[int],
              in_dims: Sequence[int]) -> np.ndarray:
    m = len(axes)
    op_t = np.asarray(op, dtype=CDTYPE).reshape(tuple(out_dims) + tuple(in_dims))
    res = np.tensordot(op_t, t, axes=(list(range(m, 2 * m)), list(axes)))
    return np.moveaxis(res, list(range(m)), list(axes))


def apply_kraus(matrix: np.ndarray, space: Space, kraus: Sequence[np.ndarray], on,
                out_dims: Sequence[int] | None = None) -> tuple[np.ndarray, Space]:
    """sum_k K_k rho K_k^+ with K_k acting on the subsystems ``on`` (d_out may differ from d_in only
    when ``on`` is a single subsystem). Returns (matrix, new space)."""
    names = as_names(on)
    axes = space.axes(names)
    in_dims = space.dims_of(names)
    if out_dims is None:
        out_dims = in_dims
    out_dims = tuple(int(d) for d in out_dims)
    if out_dims != in_dims and len(names) != 1:
        raise ValueError("a dimension-changing map must act on a single subsystem")
    n = space.n
    t = np.asarray(matrix, dtype=CDTYPE).reshape(space.dims + space.dims)
    acc = None
    for k in kraus:
        k = np.asarray(k, dtype=CDTYPE)
        if k.shape != (prod(out_dims), prod(in_dims)):
            raise ValueError(f"Kraus operator of shape {k.shape} does not map {in_dims} -> {out_dims}")
        left = _contract(t, k, axes, out_dims, in_dims)
        term = _contract(left, np.conj(k), [n + a for a in axes], out_dims, in_dims)
        acc = term if acc is None else acc + term
    if acc is None:
        raise ValueError("empty Kraus list")
    new_space = space if out_dims == in_dims else space.replace(names[0], out_dims[0])
    return acc.reshape(new_space.dim, new_space.dim), new_space


def apply_left(matrix: np.ndarray, space: Space, op: np.ndarray, on) -> np.ndarray:
    """(op on ``on``) . X for a D x D matrix X (used for expectation values and Hamiltonians)."""
    names = as_names(on)
    axes = space.axes(names)
    dims = space.dims_of(names)
    t = np.asarray(matrix, dtype=CDTYPE).reshape(space.dims + space.dims)
    return _contract(t, op, axes, dims, dims).reshape(space.dim, space.dim)


def embed(op: np.ndarray, space: Space, on) -> np.ndarray:
    """The D x D operator op (x) identity (subsystems in the order of ``on``)."""
    return apply_left(np.eye(space.dim, dtype=CDTYPE), space, op, on)


def apply_vector(psi: np.ndarray, space: Space, op: np.ndarray, on) -> np.ndarray:
    names = as_names(on)
    axes = space.axes(names)
    dims = space.dims_of(names)
    t = np.asarray(psi, dtype=CDTYPE).reshape(space.dims)
    return _contract(t, op, axes, dims, dims).reshape(space.dim)


def ptrace(matrix: np.ndarray, space: Space, keep) -> tuple[np.ndarray, Space]:
    """Reduced matrix on the subsystems ``keep`` (in the order given); all others are traced out."""
    keep = as_names(keep)
    kept_axes = space.axes(keep)
    n = space.n
    t = np.asarray(matrix, dtype=CDTYPE).reshape(space.dims + space.dims)
    ket = list(range(n))
    bra = [n + i if i in kept_axes else i for i in range(n)]
    out = [ket[a] for a in kept_axes] + [bra[a] for a in kept_axes]
    red = np.einsum(t, ket + bra, out)
    sub = space.keep(keep)
    return red.reshape(sub.dim, sub.dim), sub


def partial_transpose(matrix: np.ndarray, space: Space, on) -> np.ndarray:
    axes = space.axes(on)
    n = space.n
    t = np.asarray(matrix, dtype=CDTYPE).reshape(space.dims + space.dims)
    perm = list(range(2 * n))
    for a in axes:
        perm[a], perm[n + a] = n + a, a
    return t.transpose(perm).reshape(space.dim, space.dim)


def permute(matrix: np.ndarray, space: Space, order) -> tuple[np.ndarray, Space]:
    order = as_names(order)
    if sorted(order) != sorted(space.names):
        raise ValueError("permute needs every subsystem exactly once")
    axes = space.axes(order)
    n = space.n
    t = np.asarray(matrix, dtype=CDTYPE).reshape(space.dims + space.dims)
    t = t.transpose(list(axes) + [n + a for a in axes])
    sub = space.keep(order)
    return t.reshape(sub.dim, sub.dim), sub


def physicality(matrix: np.ndarray) -> dict[str, float]:
    """Hermiticity error, trace error and smallest eigenvalue of a would-be density matrix."""
    m = np.asarray(matrix, dtype=CDTYPE)
    herm = float(np.max(np.abs(m - dagger(m)))) if m.size else 0.0
    eig = np.linalg.eigvalsh(0.5 * (m + dagger(m)))
    return {"hermiticity_error": herm, "trace_error": float(abs(np.trace(m) - 1.0)),
            "min_eigenvalue": float(eig.min())}


def check_density(matrix: np.ndarray, atol: float = ATOL, name: str = "rho") -> None:
    m = np.asarray(matrix)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise PhysicalityError(f"{name}: not a square matrix ({m.shape})")
    if not np.all(np.isfinite(m)):
        raise PhysicalityError(f"{name}: non-finite entries")
    p = physicality(m)
    if p["hermiticity_error"] > atol:
        raise PhysicalityError(f"{name}: not Hermitian (error {p['hermiticity_error']:.2e})")
    if p["trace_error"] > atol:
        raise PhysicalityError(f"{name}: trace differs from 1 by {p['trace_error']:.2e}")
    if p["min_eigenvalue"] < -atol:
        raise PhysicalityError(f"{name}: negative eigenvalue {p['min_eigenvalue']:.2e}")


def sqrtm_psd(m: np.ndarray) -> np.ndarray:
    """Square root of a positive semidefinite Hermitian matrix (negative rounding clipped)."""
    w, v = np.linalg.eigh(0.5 * (m + dagger(m)))
    return (v * np.sqrt(np.clip(w, 0.0, None))) @ dagger(v)
