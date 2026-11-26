"""Quantum channels and instruments in general form.

Channel = linear map Phi(rho) = sum_k K_k rho K_k^+ with K_k : C^{d_in} -> C^{d_out} (Kraus 1983).
Choi matrix (input first, unnormalised, Choi 1975):

    J(Phi) = sum_ij |i><j| (x) Phi(|i><j|) = sum_k |K_k>><<K_k|,   |K>> = sum_i |i> (x) K|i>.

    completely positive  <=>  J >= 0;      trace preserving  <=>  Tr_out J = I_in  <=>  sum K^+K = I.

Superoperator (row-major vec, as v1): S = sum_k K_k (x) conj(K_k), vec(Phi(rho)) = S vec(rho).
Reshuffling: J[(i,o),(i',o')] = S[(o,o'),(i,i')].

Instrument {Phi_k} (Davies & Lewis 1970): every Phi_k CP, sum_k Phi_k TP; outcome probability
p_k = Tr Phi_k(rho) = Tr(E_k rho) with effect E_k = sum K^+K; post-measurement state Phi_k(rho)/p_k.

CPTP is checked, never assumed: constructors verify it (``check=True``) and tests verify the
library channels through their Choi matrices.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .linalg import ATOL, CDTYPE, PhysicalityError, dagger
from .operators import I2, SIGMA_MINUS, X, Y, Z, projector


class Channel:
    __slots__ = ("kraus", "name", "d_in", "d_out")

    def __init__(self, kraus: Sequence[np.ndarray], name: str = "channel", *, check: bool = True,
                 trace_preserving: bool = True, atol: float = 1e-9) -> None:
        ks = tuple(np.array(k, dtype=CDTYPE, copy=True) for k in kraus)
        if not ks:
            raise ValueError("a channel needs at least one Kraus operator")
        shape = ks[0].shape
        if len(shape) != 2 or any(k.shape != shape for k in ks):
            raise ValueError("Kraus operators must be matrices of one common shape")
        for k in ks:
            k.setflags(write=False)
        self.kraus, self.name = ks, str(name)
        self.d_out, self.d_in = int(shape[0]), int(shape[1])
        if check:
            err = self.completeness_error()
            if trace_preserving and err > atol:
                raise PhysicalityError(f"{name}: not trace preserving (|sum K^+K - I| = {err:.2e})")
            if not trace_preserving and np.linalg.eigvalsh(self.effect()).max() > 1 + atol:
                raise PhysicalityError(f"{name}: trace increasing")

    # ------------------------------------------------------------------ representations
    def effect(self) -> np.ndarray:
        """sum_k K_k^+ K_k (= I for a channel; the POVM element for an instrument branch)."""
        return sum(dagger(k) @ k for k in self.kraus)

    def completeness_error(self) -> float:
        return float(np.max(np.abs(self.effect() - np.eye(self.d_in))))

    def choi(self) -> np.ndarray:
        vs = [k.T.reshape(-1) for k in self.kraus]          # |K>>[(i, o)] = K[o, i]
        return sum(np.outer(v, v.conj()) for v in vs)

    def superoperator(self) -> np.ndarray:
        return sum(np.kron(k, k.conj()) for k in self.kraus)

    def apply(self, rho: np.ndarray) -> np.ndarray:
        rho = np.asarray(rho, dtype=CDTYPE)
        return sum(k @ rho @ dagger(k) for k in self.kraus)

    # ------------------------------------------------------------------ checks
    def is_completely_positive(self, atol: float = ATOL) -> bool:
        return bool(np.linalg.eigvalsh(self.choi()).min() >= -atol)

    def is_trace_preserving(self, atol: float = ATOL) -> bool:
        j = self.choi().reshape(self.d_in, self.d_out, self.d_in, self.d_out)
        tr_out = np.einsum("iojo->ij", j)
        return bool(np.max(np.abs(tr_out - np.eye(self.d_in))) <= atol)

    # ------------------------------------------------------------------ algebra
    def then(self, other: "Channel") -> "Channel":
        """First self, then other: {L K}."""
        if other.d_in != self.d_out:
            raise ValueError("dimension mismatch in composition")
        return Channel([l @ k for l in other.kraus for k in self.kraus], f"{other.name}*{self.name}",
                       check=False)

    def tensor(self, other: "Channel") -> "Channel":
        return Channel([np.kron(k, l) for k in self.kraus for l in other.kraus], f"{self.name}x{other.name}",
                       check=False)

    def __repr__(self) -> str:
        return f"Channel({self.name}, {self.d_in}->{self.d_out}, {len(self.kraus)} Kraus)"

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_choi(cls, j: np.ndarray, d_in: int, d_out: int, name: str = "from_choi", *,
                  atol: float = 1e-9, trace_preserving: bool = True) -> "Channel":
        j = 0.5 * (np.asarray(j, dtype=CDTYPE) + dagger(np.asarray(j, dtype=CDTYPE)))
        w, v = np.linalg.eigh(j)
        if w.min() < -atol * max(1.0, abs(w).max()):
            raise PhysicalityError(f"{name}: Choi matrix not positive (min eigenvalue {w.min():.2e})")
        ks = [math.sqrt(wk) * v[:, k].reshape(d_in, d_out).T for k, wk in enumerate(w) if wk > atol * 1e-3]
        if not ks:
            ks = [np.zeros((d_out, d_in), dtype=CDTYPE)]
        return cls(ks, name, check=True, trace_preserving=trace_preserving, atol=max(atol, 1e-8))

    @classmethod
    def from_superoperator(cls, s: np.ndarray, d_in: int, d_out: int, name: str = "from_superoperator",
                           **kw) -> "Channel":
        s = np.asarray(s, dtype=CDTYPE)
        j = s.reshape(d_out, d_out, d_in, d_in).transpose(2, 0, 3, 1).reshape(d_in * d_out, d_in * d_out)
        return cls.from_choi(j, d_in, d_out, name, **kw)


class Instrument:
    """Outcomes k -> CP branches (Channel with trace_preserving=False); sum of branches is TP."""

    __slots__ = ("branches", "labels", "name")

    def __init__(self, branches: Sequence, labels: Sequence | None = None, name: str = "instrument",
                 atol: float = 1e-9) -> None:
        bs = []
        for b in branches:
            bs.append(b if isinstance(b, Channel) else Channel(b, check=True, trace_preserving=False))
        if not bs:
            raise ValueError("an instrument needs at least one outcome")
        d = bs[0].d_in
        if any(b.d_in != d for b in bs):
            raise ValueError("all branches must have the same input dimension")
        total = sum(b.effect() for b in bs)
        err = float(np.max(np.abs(total - np.eye(d))))
        if err > atol:
            raise PhysicalityError(f"{name}: effects do not sum to the identity (error {err:.2e})")
        self.branches = tuple(bs)
        self.labels = tuple(range(len(bs))) if labels is None else tuple(labels)
        if len(self.labels) != len(bs):
            raise ValueError("one label per outcome is required")
        self.name = str(name)

    @property
    def n_outcomes(self) -> int:
        return len(self.branches)

    @property
    def d_in(self) -> int:
        return self.branches[0].d_in

    def effects(self) -> list[np.ndarray]:
        return [b.effect() for b in self.branches]

    def channel(self) -> Channel:
        """Non-selective map (outcome forgotten)."""
        return Channel([k for b in self.branches for k in b.kraus], f"{self.name}(non-selective)")

    def probabilities(self, rho, on=None) -> np.ndarray:
        p = rho.probabilities(self.effects(), on)
        return np.clip(p, 0.0, None)

    def branch_state(self, rho, outcome: int, on):
        """Unnormalised Phi_k(rho) (trace = probability)."""
        b = self.branches[outcome]
        return rho.apply_kraus(b.kraus, on, None if b.d_out == b.d_in else b.d_out)

    def update(self, rho, outcome: int, on):
        return self.branch_state(rho, outcome, on).normalized()

    def __repr__(self) -> str:
        return f"Instrument({self.name}, {self.n_outcomes} outcomes, d={self.d_in})"


def _p(name: str, p: float) -> float:
    p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"{name}: parameter must lie in [0, 1], got {p}")
    return p


# ---------------------------------------------------------------------- library
def identity(d: int = 2) -> Channel:
    return Channel([np.eye(d)], "identity")


def unitary(u: np.ndarray, name: str = "unitary") -> Channel:
    return Channel([u], name)


def depolarizing(p: float, d: int = 2) -> Channel:
    """rho -> (1 - p) rho + p Tr(rho) I/d (Nielsen & Chuang 2010, eq. 8.100 for d = 2)."""
    p = _p("depolarizing", p)
    if d == 2:
        return Channel([math.sqrt(1 - 0.75 * p) * I2, math.sqrt(p / 4) * X, math.sqrt(p / 4) * Y,
                        math.sqrt(p / 4) * Z], f"depolarizing({p:g})")
    phi = np.eye(d).reshape(-1)                                   # |I>> (input (x) output)
    j = (1 - p) * np.outer(phi, phi) + p * np.eye(d * d) / d
    return Channel.from_choi(j, d, d, f"depolarizing({p:g}, d={d})")


def dephasing(p: float) -> Channel:
    """Off-diagonal elements (Z basis) multiplied by 1 - p."""
    p = _p("dephasing", p)
    return Channel([math.sqrt(1 - p / 2) * I2, math.sqrt(p / 2) * Z], f"dephasing({p:g})")


def amplitude_damping(gamma: float) -> Channel:
    """|1> -> |0> with probability gamma (Nielsen & Chuang 2010, eq. 8.108); |0> ground."""
    g = _p("amplitude_damping", gamma)
    return Channel([np.array([[1, 0], [0, math.sqrt(1 - g)]]), math.sqrt(g) * SIGMA_MINUS],
                   f"amplitude_damping({g:g})")


def generalized_amplitude_damping(gamma: float, p_ground: float) -> Channel:
    """Thermal relaxation towards (p_ground, 1 - p_ground) (Nielsen & Chuang 2010, eq. 8.111)."""
    g, p = _p("gamma", gamma), _p("p_ground", p_ground)
    e0 = math.sqrt(p) * np.array([[1, 0], [0, math.sqrt(1 - g)]])
    e1 = math.sqrt(p) * math.sqrt(g) * SIGMA_MINUS
    e2 = math.sqrt(1 - p) * np.array([[math.sqrt(1 - g), 0], [0, 1]])
    e3 = math.sqrt(1 - p) * math.sqrt(g) * SIGMA_MINUS.conj().T
    return Channel([e0, e1, e2, e3], f"GAD({g:g}, {p:g})")


def pauli_channel(px: float, py: float, pz: float) -> Channel:
    s = px + py + pz
    if min(px, py, pz) < 0 or s > 1 + 1e-12:
        raise ValueError("Pauli probabilities must be >= 0 and sum to <= 1")
    return Channel([math.sqrt(max(1 - s, 0.0)) * I2, math.sqrt(px) * X, math.sqrt(py) * Y, math.sqrt(pz) * Z],
                   f"pauli({px:g},{py:g},{pz:g})")


def bit_flip(p: float) -> Channel:
    return pauli_channel(_p("bit_flip", p), 0.0, 0.0)


def phase_flip(p: float) -> Channel:
    return pauli_channel(0.0, 0.0, _p("phase_flip", p))


def erasure(p: float, d: int = 2) -> Channel:
    """With probability p the system is replaced by the flag |e> = |d> (output dimension d + 1)."""
    p = _p("erasure", p)
    keep = np.zeros((d + 1, d))
    keep[:d, :d] = math.sqrt(1 - p) * np.eye(d)
    ks = [keep]
    for i in range(d):
        k = np.zeros((d + 1, d))
        k[d, i] = math.sqrt(p)
        ks.append(k)
    return Channel(ks, f"erasure({p:g})")


def thermal_relaxation(t: float, t1: float, t2: float | None = None, n_th: float = 0.0) -> Channel:
    """Finite-time solution of the T1 / T2 Lindblad equation (environment.thermal_relaxation) as a
    channel: populations relax with rate gamma1 (2 n_th + 1) to n_th / (2 n_th + 1); coherences decay
    as exp(-t / T2). Requires T2 <= 2 T1 / (2 n_th + 1)."""
    g1 = 1.0 / t1
    gp = (2 * n_th + 1) * g1
    t2 = 2.0 / gp if t2 is None else float(t2)
    if 1.0 / t2 < gp / 2 - 1e-12:
        raise ValueError("T2 cannot exceed 2 T1 / (2 n_th + 1)")
    gamma = 1.0 - math.exp(-gp * t)
    p_ground = (n_th + 1) / (2 * n_th + 1)
    gad = generalized_amplitude_damping(gamma, p_ground)
    residual = math.exp(-t / t2) / math.sqrt(1.0 - gamma)          # extra coherence factor beyond GAD
    return gad.then(dephasing(min(max(1.0 - residual, 0.0), 1.0)))


def replacement(sigma: np.ndarray, d_in: int, name: str = "replace") -> Channel:
    """rho -> Tr(rho) sigma (discard and re-prepare): the causal break of process-tensor tests."""
    sigma = np.asarray(sigma, dtype=CDTYPE)
    w, v = np.linalg.eigh(0.5 * (sigma + dagger(sigma)))
    ks = [math.sqrt(max(wk, 0.0)) * np.outer(v[:, a], np.eye(d_in)[i]) for a, wk in enumerate(w) if wk > 1e-15
          for i in range(d_in)]
    return Channel(ks, name)


def measure_and_prepare(basis_vectors: Sequence[np.ndarray], prepared: Sequence[np.ndarray],
                        name: str = "measure_prepare") -> Channel:
    """Entanglement-breaking channel: measure in an orthonormal basis, prepare state sigma_k."""
    ks = []
    for v, s in zip(basis_vectors, prepared):
        s = np.asarray(s, dtype=CDTYPE)
        w, u = np.linalg.eigh(0.5 * (s + dagger(s)))
        for a, wk in enumerate(w):
            if wk > 1e-15:
                ks.append(math.sqrt(wk) * np.outer(u[:, a], np.conj(np.asarray(v, dtype=CDTYPE))))
    return Channel(ks, name)


def random_channel(d_in: int, d_out: int, rng: np.random.Generator, n_kraus: int = 3) -> Channel:
    """Random CPTP map: Stinespring isometry from a QR-orthonormalised complex Gaussian matrix."""
    g = rng.normal(size=(d_out * n_kraus, d_in)) + 1j * rng.normal(size=(d_out * n_kraus, d_in))
    q, _ = np.linalg.qr(g)
    return Channel([q[k * d_out:(k + 1) * d_out, :] for k in range(n_kraus)], "random")


def random_instrument(d: int, rng: np.random.Generator, n_outcomes: int = 2, n_kraus: int = 2) -> Instrument:
    ch = random_channel(d, d, rng, n_outcomes * n_kraus)
    ks = ch.kraus
    return Instrument([Channel(ks[i * n_kraus:(i + 1) * n_kraus], check=False, trace_preserving=False)
                       for i in range(n_outcomes)], name="random")


__all__ = ["Channel", "Instrument", "identity", "unitary", "depolarizing", "dephasing", "amplitude_damping",
           "generalized_amplitude_damping", "pauli_channel", "bit_flip", "phase_flip", "erasure",
           "thermal_relaxation", "replacement", "measure_and_prepare", "random_channel", "random_instrument",
           "projector"]
