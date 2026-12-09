"""Generalized probabilistic theories at the level of behaviours (bipartite "boxes").

A box is p(a, b | x, y) with outcomes a, b in {0, 1} (values +1 / -1) and settings x, y in {0, 1}
(Barrett 2007; Popescu & Rohrlich 1994). Nothing about states or dynamics is assumed: this is the
most general operational description of what two parties can see, and the place where the
question "does Alice's setting change Bob's statistics" is a property of the box itself:

    no-signalling A -> B :  sum_a p(a, b | x, y) independent of x       (for every b, y)
    no-signalling B -> A :  sum_b p(a, b | x, y) independent of y

The set of no-signalling boxes is a polytope containing the quantum set, which contains the local
polytope (convex hull of the 16 deterministic strategies). CHSH = E00 + E01 + E10 - E11 <= 2
(local), <= 2 sqrt 2 (quantum, Tsirelson 1980), <= 4 (no-signalling, PR box).

``local_decomposition`` tests membership of the local polytope by a linear programme: is p a convex
combination of the 16 deterministic boxes? ``signalling_box`` is a labelled control: Bob's outcome
copies Alice's setting.

Audit (2026-12): violating a Bell inequality and signalling are DIFFERENT properties and are
reported separately (``describe``: ``bell_violation`` and ``signalling``). The PR box violates CHSH
maximally and does not signal; a box can signal without violating CHSH. A Bell violation is never
evidence of information transfer. ``signalling_box`` is category 3 (explicit channel by definition).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

VALUES = np.array([1, -1])


@dataclass(frozen=True)
class Box:
    p: np.ndarray            # p[a, b, x, y]
    name: str = "box"
    premises: tuple[str, ...] = ()
    channels: tuple = ()             # categories.Channel declared by the box's definition (audit 2026-12)

    def __post_init__(self) -> None:
        p = np.asarray(self.p, dtype=float)
        if p.shape != (2, 2, 2, 2):
            raise ValueError("binary box: p[a, b, x, y] of shape (2, 2, 2, 2)")
        if p.min() < -1e-12 or np.max(np.abs(p.sum(axis=(0, 1)) - 1)) > 1e-9:
            raise ValueError("p(., . | x, y) must be a probability distribution for every x, y")
        object.__setattr__(self, "p", p)

    # ------------------------------------------------------------------ marginals and correlators
    def bob_marginal(self) -> np.ndarray:
        """p(b | x, y) as [b, x, y]."""
        return self.p.sum(axis=0)

    def alice_marginal(self) -> np.ndarray:
        """p(a | x, y) as [a, x, y]."""
        return self.p.sum(axis=1)

    def correlator(self, x: int, y: int) -> float:
        return float(VALUES @ self.p[:, :, x, y] @ VALUES)

    def chsh(self) -> float:
        return self.correlator(0, 0) + self.correlator(0, 1) + self.correlator(1, 0) - self.correlator(1, 1)

    # ------------------------------------------------------------------ signalling
    def signalling_a_to_b(self) -> float:
        """max over y, x, x' of the TV distance of Bob's outcome law between Alice's settings."""
        m = self.bob_marginal()
        return float(max(0.5 * np.abs(m[:, 0, y] - m[:, 1, y]).sum() for y in (0, 1)))

    def signalling_b_to_a(self) -> float:
        m = self.alice_marginal()
        return float(max(0.5 * np.abs(m[:, x, 0] - m[:, x, 1]).sum() for x in (0, 1)))

    def is_no_signalling(self, tol: float = 1e-9) -> bool:
        return self.signalling_a_to_b() <= tol and self.signalling_b_to_a() <= tol

    # ------------------------------------------------------------------ local polytope
    def is_local(self, tol: float = 1e-9) -> bool:
        return local_decomposition(self, tol) is not None

    def describe(self) -> dict:
        from ..categories import category_of

        return {"name": self.name, "chsh": self.chsh(), "signalling_a_to_b": self.signalling_a_to_b(),
                "signalling_b_to_a": self.signalling_b_to_a(), "local": self.is_local(),
                "bell_violation": abs(self.chsh()) > 2 + 1e-9, "premises": list(self.premises),
                "category": category_of(self.channels), "channels": [c.describe() for c in self.channels]}


def deterministic_boxes() -> list[np.ndarray]:
    """The 16 local deterministic strategies a = f(x), b = g(y)."""
    out = []
    for fa in itertools.product((0, 1), repeat=2):
        for fb in itertools.product((0, 1), repeat=2):
            p = np.zeros((2, 2, 2, 2))
            for x, y in itertools.product((0, 1), repeat=2):
                p[fa[x], fb[y], x, y] = 1.0
            out.append(p)
    return out


def local_decomposition(box: Box, tol: float = 1e-9) -> np.ndarray | None:
    """Weights w >= 0, sum w = 1, with sum_k w_k D_k = p (linear programme), or None."""
    d = np.array([b.reshape(-1) for b in deterministic_boxes()]).T          # (16 entries, 16 strategies)
    a_eq = np.vstack([d, np.ones((1, 16))])
    b_eq = np.concatenate([box.p.reshape(-1), [1.0]])
    res = linprog(np.zeros(16), A_eq=a_eq, b_eq=b_eq, bounds=[(0, None)] * 16, method="highs")
    if not res.success:
        return None
    return res.x if np.max(np.abs(a_eq @ res.x - b_eq)) <= max(tol, 1e-9) else None


# --------------------------------------------------------------------------- named boxes
def pr_box(name: str = "PR") -> Box:
    """a XOR b = x AND y, uniform marginals (Popescu & Rohrlich 1994): CHSH = 4, no-signalling."""
    p = np.zeros((2, 2, 2, 2))
    for a, b, x, y in itertools.product((0, 1), repeat=4):
        p[a, b, x, y] = 0.5 if (a ^ b) == (x & y) else 0.0
    return Box(p, name, ("correlations stronger than quantum (CHSH = 4); no state space, no dynamics",))


def mixture(boxes, weights, name: str = "mixture") -> Box:
    p = sum(w * b.p for b, w in zip(boxes, weights))
    chans = tuple(dict.fromkeys(c for b, w in zip(boxes, weights) if w > 0 for c in b.channels))
    return Box(p, name, (), chans)


def white_noise(name: str = "white noise") -> Box:
    return Box(np.full((2, 2, 2, 2), 0.25), name)


def quantum_box(rho_ab: np.ndarray, alice_axes, bob_axes, name: str = "quantum") -> Box:
    """p(a, b | x, y) = Tr[(P_a^x (x) P_b^y) rho] for projective qubit measurements along the axes."""
    from ..operators import I2, pauli_vector

    p = np.zeros((2, 2, 2, 2))
    for x, ax in enumerate(alice_axes):
        for y, by in enumerate(bob_axes):
            sa, sb = pauli_vector(ax), pauli_vector(by)
            for a, b in itertools.product((0, 1), repeat=2):
                pa, pb = (I2 + VALUES[a] * sa) / 2, (I2 + VALUES[b] * sb) / 2
                p[a, b, x, y] = float(np.real(np.trace(np.kron(pa, pb) @ rho_ab)))
    return Box(p, name, ("standard quantum mechanics: Born rule on a two-qubit state",))


def tsirelson_settings():
    """Optimal CHSH axes for |Phi+> in the x-z plane (CHSH = 2 sqrt 2 with T = diag(1, -1, 1))."""
    s = 1 / math.sqrt(2)
    return [(0, 0, 1), (1, 0, 0)], [(s, 0, s), (-s, 0, s)]


def signalling_box(strength: float = 1.0, name: str = "signalling (labelled control)") -> Box:
    """Labelled control: with probability ``strength`` Bob's outcome equals Alice's setting."""
    q = float(strength)
    p = np.zeros((2, 2, 2, 2))
    for a, b, x, y in itertools.product((0, 1), repeat=4):
        pb = q * (1.0 if b == x else 0.0) + (1 - q) * 0.5
        p[a, b, x, y] = 0.5 * pb
    from ..categories import EXPLICIT_CHANNEL, Channel

    ch = Channel("box_definition", "A->B", "Bob's outcome copies Alice's setting x with probability `strength` "
                 "(written into p(a, b | x, y) by hand)", "qhkc_sim.models.gpt:signalling_box", EXPLICIT_CHANNEL)
    return Box(p, name, ("Bob's outcome depends on Alice's setting: a signalling channel, put in by hand",), (ch,))
