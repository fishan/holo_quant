"""Time evolution (QuantumDynamics): Hamiltonians, GKSL generators, propagators, BLP measure.

von Neumann / GKSL (Gorini, Kossakowski & Sudarshan 1976; Lindblad 1976), hbar = 1:

    d rho / dt = -i [H(t), rho] + sum_k g_k(t) ( L_k rho L_k^+ - 1/2 {L_k^+ L_k, rho} ),   g_k >= 0.

Row-major vectorisation vec(A X B) = (A (x) B^T) vec(X) gives the generator

    G = -i (H (x) I - I (x) H^T) + sum_k g_k ( L_k (x) L_k^* - 1/2 L_k^+L_k (x) I - 1/2 I (x) (L_k^+L_k)^T ).

Propagation:
* "expm"   : exact exponential for time-independent segments; time-dependent segments use the
             exponential midpoint rule with step <= max_step (second order), split at the
             breakpoints of the protocol (pulse edges) so that piecewise-constant drives are exact;
* "ode"    : Runge-Kutta (DOP853) on the matrix equation, no D^2 x D^2 superoperator (large D);
* "krylov" : scipy.sparse.linalg.expm_multiply with a sparse generator (static segments, large D).

BLP non-Markovianity (Breuer, Laine & Piilo 2009): N = sum of the increases of the trace
distance D(rho_1(t), rho_2(t)) along a time grid (the discretised integral of sigma > 0).
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

from .linalg import CDTYPE, dagger, embed
from .space import Space, as_names, check_operator
from .state import DensityMatrix

Coefficient = float | Callable[[float], float]


def mark(f: Callable[[float], float], *, piecewise_constant: bool = False, support=None) -> Callable[[float], float]:
    """Declare how a time-dependent coefficient varies, so the propagator subdivides only where needed:
    ``piecewise_constant`` -- constant between the term's breakpoints (one exact exponential per piece);
    ``support=(t_start, t_end)`` -- identically zero outside [t_start, t_end).
    An unmarked callable is treated as varying everywhere (midpoint rule with max_step throughout)."""
    f.piecewise_constant = bool(piecewise_constant)
    f.support = None if support is None else (float(support[0]), float(support[1]))
    return f


class _Term:
    __slots__ = ("coef", "matrix", "on", "breakpoints", "label")

    def __init__(self, coef, matrix, on, breakpoints=(), label=""):
        self.coef, self.matrix, self.on = coef, matrix, on
        self.breakpoints, self.label = tuple(float(b) for b in breakpoints), label

    def value(self, t: float) -> float:
        return float(self.coef(t)) if callable(self.coef) else float(self.coef)

    def varies_in(self, a: float, b: float) -> bool:
        """May the coefficient vary inside (a, b) (an interval between consecutive breakpoints)?"""
        if not callable(self.coef) or getattr(self.coef, "piecewise_constant", False):
            return False
        sup = getattr(self.coef, "support", None)
        return sup is None or (sup[0] < b and a < sup[1])


class Hamiltonian:
    """H(t) = sum_j c_j(t) O_j with O_j Hermitian operators on named subsystems."""

    def __init__(self, space: Space, terms: Iterable = ()) -> None:
        self.space = space
        self.terms: list[_Term] = []
        for term in terms:
            self.add(*term)

    def add(self, coef: Coefficient, op: np.ndarray, on, breakpoints: Sequence[float] = (), label: str = "") -> "Hamiltonian":
        op = np.asarray(op, dtype=CDTYPE)
        check_operator(op, self.space.dims_of(on), "Hamiltonian term")
        if np.max(np.abs(op - dagger(op))) > 1e-12:
            raise ValueError(f"Hamiltonian term {label or on} is not Hermitian")
        self.terms.append(_Term(coef, embed(op, self.space, on), as_names(on), breakpoints, label))
        return self

    @property
    def time_dependent(self) -> bool:
        return any(callable(t.coef) for t in self.terms)

    @property
    def breakpoints(self) -> tuple[float, ...]:
        return tuple(sorted({b for t in self.terms for b in t.breakpoints}))

    def matrix(self, t: float = 0.0) -> np.ndarray:
        h = np.zeros((self.space.dim, self.space.dim), dtype=CDTYPE)
        for term in self.terms:
            c = term.value(t)
            if c != 0.0:
                h += c * term.matrix
        return h

    def __add__(self, other: "Hamiltonian") -> "Hamiltonian":
        if other.space != self.space:
            raise ValueError("Hamiltonians on different spaces")
        out = Hamiltonian(self.space)
        out.terms = self.terms + other.terms
        return out


def generator_matrix(h: np.ndarray, jumps: Sequence[tuple[float, np.ndarray]]) -> np.ndarray:
    d = h.shape[0]
    eye = np.eye(d, dtype=CDTYPE)
    g = -1j * (np.kron(h, eye) - np.kron(eye, h.T))
    for rate, l in jumps:
        if rate == 0.0:
            continue
        if rate < 0:
            raise ValueError("GKSL rates must be non-negative")
        ld = dagger(l) @ l
        g += rate * (np.kron(l, l.conj()) - 0.5 * np.kron(ld, eye) - 0.5 * np.kron(eye, ld.T))
    return g


class Lindbladian:
    """GKSL generator from a Hamiltonian and dissipators (rate, L, on); rates may depend on t."""

    def __init__(self, hamiltonian: Hamiltonian, dissipators: Iterable = ()) -> None:
        self.hamiltonian = hamiltonian
        self.space = hamiltonian.space
        self.dissipators: list[_Term] = []
        for d in dissipators:
            rate, op, on = d[:3]
            bps = d[3] if len(d) > 3 else ()
            op = np.asarray(op, dtype=CDTYPE)
            check_operator(op, self.space.dims_of(on), "jump operator")
            if not callable(rate) and rate < 0:
                raise ValueError("GKSL rates must be non-negative")
            self.dissipators.append(_Term(rate, embed(op, self.space, on), as_names(on), bps))

    @property
    def time_dependent(self) -> bool:
        return self.hamiltonian.time_dependent or any(callable(d.coef) for d in self.dissipators)

    @property
    def breakpoints(self) -> tuple[float, ...]:
        return tuple(sorted(set(self.hamiltonian.breakpoints) | {b for d in self.dissipators for b in d.breakpoints}))

    def jumps(self, t: float) -> list[tuple[float, np.ndarray]]:
        return [(d.value(t), d.matrix) for d in self.dissipators]

    def generator(self, t: float = 0.0) -> np.ndarray:
        return generator_matrix(self.hamiltonian.matrix(t), self.jumps(t))

    def rhs(self, t: float, rho: np.ndarray) -> np.ndarray:
        """d rho / dt in matrix form (no superoperator)."""
        h = self.hamiltonian.matrix(t)
        out = -1j * (h @ rho - rho @ h)
        for rate, l in self.jumps(t):
            if rate:
                ld = dagger(l) @ l
                out += rate * (l @ rho @ dagger(l) - 0.5 * (ld @ rho + rho @ ld))
        return out

    # ------------------------------------------------------------------ propagators
    def _segments(self, t0: float, t1: float, max_step: float) -> list[tuple[float, float]]:
        cuts = [t0] + [b for b in self.breakpoints if t0 < b < t1] + [t1]
        segs = []
        terms = list(self.hamiltonian.terms) + list(self.dissipators)
        for a, b in zip(cuts[:-1], cuts[1:]):
            varies = any(t.varies_in(a, b) for t in terms)
            n = 1 if not varies else max(1, math.ceil((b - a) / max_step - 1e-12))
            h = (b - a) / n
            segs += [(a + i * h, a + (i + 1) * h) for i in range(n)]
        return segs

    def propagator(self, t0: float, t1: float, max_step: float = 1e-2) -> np.ndarray:
        """Superoperator P with vec(rho(t1)) = P vec(rho(t0))."""
        d2 = self.space.dim ** 2
        p = np.eye(d2, dtype=CDTYPE)
        if t1 == t0:
            return p
        for a, b in self._segments(t0, t1, max_step):
            p = expm(self.generator(0.5 * (a + b)) * (b - a)) @ p
        return p

    def evolve(self, rho: DensityMatrix, times: Sequence[float], *, method: str = "expm",
               max_step: float = 1e-2, rtol: float = 1e-10, atol: float = 1e-12) -> list[DensityMatrix]:
        """States at the given (increasing) times, starting from rho at times[0]."""
        times = [float(t) for t in times]
        if any(b < a for a, b in zip(times[:-1], times[1:])):
            raise ValueError("times must be non-decreasing")
        d = self.space.dim
        out = [rho]
        if method == "expm":
            v = rho.matrix.reshape(-1)
            for a, b in zip(times[:-1], times[1:]):
                v = self.propagator(a, b, max_step) @ v
                out.append(DensityMatrix(v.reshape(d, d), self.space, validate=False))
        elif method == "ode":
            def f(t, y):
                return self.rhs(t, y.reshape(d, d)).reshape(-1)
            sol = solve_ivp(f, (times[0], times[-1]), rho.matrix.reshape(-1).astype(CDTYPE), t_eval=times,
                            method="DOP853", rtol=rtol, atol=atol, max_step=max_step if self.time_dependent else np.inf)
            if not sol.success:
                raise RuntimeError(sol.message)
            out = [DensityMatrix(sol.y[:, i].reshape(d, d), self.space, validate=False) for i in range(len(times))]
        elif method == "krylov":
            if self.time_dependent:
                raise ValueError("krylov propagation is for time-independent generators")
            grid = np.linspace(times[0], times[-1], len(times))
            if len(times) > 1 and not np.allclose(grid, times):
                raise ValueError("krylov method needs an equally spaced time grid")
            g = sparse.csr_matrix(self.generator(0.0))
            ys = expm_multiply(g, rho.matrix.reshape(-1), start=times[0], stop=times[-1], num=len(times),
                               endpoint=True) if len(times) > 1 else [rho.matrix.reshape(-1)]
            out = [DensityMatrix(np.asarray(y).reshape(d, d), self.space, validate=False) for y in ys]
        else:
            raise ValueError(f"unknown method {method!r}")
        return out


def unitary_propagator(h: Hamiltonian, t0: float, t1: float, max_step: float = 1e-2) -> np.ndarray:
    """U(t1, t0) = T exp(-i int H dt) (exact for static H; exponential midpoint rule otherwise)."""
    lind = Lindbladian(h)
    u = np.eye(h.space.dim, dtype=CDTYPE)
    for a, b in lind._segments(t0, t1, max_step):
        u = expm(-1j * h.matrix(0.5 * (a + b)) * (b - a)) @ u
    return u


def blp(distances: Sequence[float]) -> float:
    """BLP measure on a time grid: sum of the positive increments of the trace distance."""
    d = np.asarray(distances, dtype=float)
    inc = np.diff(d)
    return float(np.sum(inc[inc > 0]))
