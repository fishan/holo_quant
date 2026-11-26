"""Correlation and information measures (CorrelationAnalyzer).

| function                       | definition                                                      | reference              |
|--------------------------------|-----------------------------------------------------------------|------------------------|
| entropy(rho)                   | S = -Tr rho log2 rho                                            | Nielsen & Chuang 11.3  |
| mutual_information(rho, a, b)  | I(A:B) = S(A) + S(B) - S(AB)                                    | Nielsen & Chuang 11.3  |
| conditional_entropy            | S(A|B) = S(AB) - S(B)                                           |                        |
| concurrence(rho)               | max(0, l1 - l2 - l3 - l4), l = sqrt eig(rho (YxY) rho* (YxY))   | Wootters 1998          |
| negativity(rho, a)             | (||rho^{T_a}||_1 - 1)/2 ; log_negativity = log2 ||rho^{T_a}||_1  | Vidal & Werner 2002    |
| correlation_tensor             | T_ij = Tr[(sigma_i x sigma_j) rho]                              |                        |
| chsh_max                       | 2 sqrt(t1 + t2), t = two largest eigenvalues of T^T T           | Horodecki 1995         |
| chsh_value                     | E(a0,b0) + E(a0,b1) + E(a1,b0) - E(a1,b1), E(a,b) = a.T.b       | CHSH 1969              |
| joint_distribution             | P(k, l) = Tr[(E_k x F_l) rho_ab]                                |                        |
| classical_mutual_information   | sum P log2 P / (P_a P_b)                                        |                        |
| trace_distance / fidelity      | ||r - s||_1 / 2 ; (Tr sqrt(sqrt r s sqrt r))^2                  | Nielsen & Chuang 9.2   |
| distinguishability             | Helstrom: max success of one-shot discrimination = (1 + D)/2    | Helstrom 1976          |
"""
from __future__ import annotations

import numpy as np

from .linalg import CDTYPE, sqrtm_psd
from .operators import X, Y, Z
from .space import as_names
from .state import DensityMatrix

PAULIS = (X, Y, Z)


def _m(rho) -> np.ndarray:
    return rho.matrix if isinstance(rho, DensityMatrix) else np.asarray(rho, dtype=CDTYPE)


def entropy(rho, base: float = 2.0) -> float:
    w = np.linalg.eigvalsh(0.5 * (_m(rho) + _m(rho).conj().T))
    w = w[w > 1e-15]
    return float(-np.sum(w * np.log(w)) / np.log(base))


def mutual_information(rho: DensityMatrix, a, b) -> float:
    a, b = as_names(a), as_names(b)
    return entropy(rho.ptrace(a)) + entropy(rho.ptrace(b)) - entropy(rho.ptrace(a + b))


def conditional_entropy(rho: DensityMatrix, a, b) -> float:
    a, b = as_names(a), as_names(b)
    return entropy(rho.ptrace(a + b)) - entropy(rho.ptrace(b))


def concurrence(rho: DensityMatrix, a: str = "A", b: str = "B") -> float:
    m = rho.ptrace((a, b)).matrix
    yy = np.kron(Y, Y)
    lam = np.sqrt(np.abs(np.linalg.eigvals(m @ yy @ m.conj() @ yy).real))
    lam = np.sort(lam)[::-1]
    return float(max(0.0, lam[0] - lam[1] - lam[2] - lam[3]))


def negativity(rho: DensityMatrix, a, b=None) -> float:
    sub = rho if b is None else rho.ptrace(as_names(a) + as_names(b))
    pt = sub.partial_transpose(a)
    return float((np.sum(np.abs(np.linalg.eigvalsh(0.5 * (pt + pt.conj().T)))) - 1) / 2)


def log_negativity(rho: DensityMatrix, a, b=None) -> float:
    return float(np.log2(2 * negativity(rho, a, b) + 1))


def bloch_vector(rho: DensityMatrix, name: str) -> np.ndarray:
    r = rho.ptrace(name)
    return np.array([r.expectation(p) for p in PAULIS])


def correlation_tensor(rho: DensityMatrix, a: str = "A", b: str = "B") -> np.ndarray:
    m = rho.ptrace((a, b)).matrix
    return np.array([[float(np.real(np.trace(np.kron(si, sj) @ m))) for sj in PAULIS] for si in PAULIS])


def chsh_max(rho: DensityMatrix, a: str = "A", b: str = "B") -> float:
    t = correlation_tensor(rho, a, b)
    ev = np.sort(np.linalg.eigvalsh(t.T @ t))[::-1]
    return float(2 * np.sqrt(max(ev[0] + ev[1], 0.0)))


def chsh_value(rho: DensityMatrix, a0, a1, b0, b1, a: str = "A", b: str = "B") -> float:
    t = correlation_tensor(rho, a, b)
    e = lambda u, v: float(np.asarray(u) @ t @ np.asarray(v))           # noqa: E731
    return e(a0, b0) + e(a0, b1) + e(a1, b0) - e(a1, b1)


def joint_distribution(rho: DensityMatrix, inst_a, on_a, inst_b, on_b) -> np.ndarray:
    on_a, on_b = as_names(on_a), as_names(on_b)
    sub = rho.ptrace(on_a + on_b).matrix
    return np.array([[float(np.real(np.trace(np.kron(ea, eb) @ sub))) for eb in inst_b.effects()]
                     for ea in inst_a.effects()])


def classical_mutual_information(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    p = p / p.sum()
    pa, pb = p.sum(axis=1, keepdims=True), p.sum(axis=0, keepdims=True)
    mask = p > 0
    return float(np.sum(p[mask] * np.log2(p[mask] / (pa @ pb)[mask])))


def covariance(p: np.ndarray, values_a, values_b) -> float:
    p = np.asarray(p, dtype=float)
    va, vb = np.asarray(values_a, dtype=float), np.asarray(values_b, dtype=float)
    ea, eb = p.sum(axis=1) @ va, p.sum(axis=0) @ vb
    return float(va @ p @ vb - ea * eb)


def trace_distance(r, s) -> float:
    d = _m(r) - _m(s)
    return float(0.5 * np.sum(np.abs(np.linalg.eigvalsh(0.5 * (d + d.conj().T)))))


def fidelity(r, s) -> float:
    sr = sqrtm_psd(_m(r))
    return float(np.real(np.trace(sqrtm_psd(sr @ _m(s) @ sr))) ** 2)


def distinguishability(r, s) -> float:
    """Helstrom bound: best success probability of telling r from s in one shot (equal priors)."""
    return 0.5 * (1.0 + trace_distance(r, s))
