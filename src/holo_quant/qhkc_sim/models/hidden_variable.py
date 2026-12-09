"""Toner–Bacon model of the singlet: shared randomness PLUS ONE CLASSICAL BIT FROM ALICE TO BOB.

CATEGORY 3 (``categories.EXPLICIT_CHANNEL``): a model with an explicit communication channel. It is
NOT a model of transmission through entanglement and NOT a model of hidden-variable theories in
general or of de Broglie–Bohm theory; its results must never be counted as evidence that
information can pass through an entangled pair alone (audit 2026-12).

Toner & Bacon (PRL 91, 187904, 2003) answer "how much classical communication is needed to
simulate the singlet": shared lambda = (l1, l2), independent and uniform on the unit sphere;
Alice (axis a) and Bob (axis b) output

    A = -sgn(a.l1),   c = sgn(a.l1) sgn(a.l2)   (the bit Alice SENDS to Bob; depends on her axis a),
    B = sgn(b.(l1 + c l2)),

which reproduces the singlet exactly: <A> = <B> = 0, <AB> = -a.b. In the code the bit is the
variable ``c`` of ``TonerBacon.outcomes`` (computed from Alice's axis and passed into Bob's formula).

Regimes, kept separate:
* equilibrium (delta = 0): l1, l2 uniform; the bit is sent, but Bob's marginal does not depend on
  a (the bit is "hidden" in the marginal, visible only in correlations);
* non-equilibrium (delta != 0, an assumption): l1 has density (1 + delta l1.u) / (4 pi). Bob's
  marginal then depends on Alice's axis -- ENTIRELY through the bit c: with the bit cut
  (``communicate=False``, c := +1) Bob's outputs are bit-for-bit independent of Alice's axis for
  every delta (checked in the audit study and in tests). The non-equilibrium idea is borrowed from
  Valentini (1991), who discusses it for de Broglie–Bohm theory; nothing of that theory is
  implemented here.

``communicate=False`` is the local shared-randomness model without the bit (a control: no channel,
no signalling; its correlations obey Bell inequalities).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..categories import ENTANGLEMENT_ONLY, EXPLICIT_CHANNEL, Channel
from .gpt import Box

BIT_CHANNEL = Channel("classical_bit", "A->B",
                      "one classical bit c = sgn(a.l1) sgn(a.l2) per pair, computed from Alice's measurement axis a "
                      "and used in Bob's output B = sgn(b.(l1 + c l2))",
                      "qhkc_sim.models.hidden_variable:TonerBacon.outcomes (variable c)", EXPLICIT_CHANNEL)


def sphere(n: int, rng: np.random.Generator, delta: float = 0.0, u=(0.0, 0.0, 1.0)) -> np.ndarray:
    """n unit vectors with density (1 + delta v.u) / (4 pi): the component along u is drawn by the
    exact inverse CDF F(s) = (s + 1)/2 + delta (s^2 - 1)/4, the azimuth uniformly."""
    if abs(delta) > 1:
        raise ValueError("|delta| must be <= 1 for a positive density")
    w = rng.random(n)
    if delta == 0:
        s = 2 * w - 1
    else:
        s = (-1 + np.sqrt((1 - delta) ** 2 + 4 * delta * w)) / delta
    phi = 2 * np.pi * rng.random(n)
    r = np.sqrt(np.clip(1 - s * s, 0, None))
    local = np.stack([r * np.cos(phi), r * np.sin(phi), s], axis=1)
    u = np.asarray(u, dtype=float) / np.linalg.norm(u)
    # rotation taking z to u (Rodrigues); identity when u = z
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(z, u), float(z @ u)
    if np.linalg.norm(v) < 1e-12:
        rot = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        rot = np.eye(3) + k + k @ k * (1 / (1 + c))
    return local @ rot.T


@dataclass(frozen=True)
class TonerBacon:
    delta: float = 0.0
    bias_axis: tuple = (0.0, 0.0, 1.0)
    name: str = "toner_bacon"
    communicate: bool = True          # False: the bit is cut (c := +1), a local shared-randomness control

    @property
    def channels(self) -> tuple:
        return (BIT_CHANNEL,) if self.communicate else ()

    @property
    def category(self) -> int:
        return EXPLICIT_CHANNEL if self.communicate else ENTANGLEMENT_ONLY

    @property
    def premises(self) -> tuple[str, ...]:
        out = ("shared random variables l1, l2 on the sphere fix both outcomes deterministically",
               ("EXPLICIT COMMUNICATION: one classical bit c = sgn(a.l1) sgn(a.l2) is sent from Alice to Bob per "
                "pair (category 3 -- not a property of an entangled pair)") if self.communicate else
               "no communication: the bit is cut (c := +1); local shared-randomness control")
        if self.delta:
            out += (f"NON-EQUILIBRIUM: l1 has density (1 + {self.delta:g} l1.u)/(4 pi), u = {tuple(self.bias_axis)} "
                    "(an assumption beyond quantum mechanics)",)
        else:
            out += ("equilibrium: l1, l2 uniform (reproduces the singlet exactly)",)
        return out

    def outcomes(self, a, b, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        a, b = (np.asarray(v, dtype=float) / np.linalg.norm(v) for v in (a, b))
        l1 = sphere(n, rng, self.delta, self.bias_axis)
        l2 = sphere(n, rng)
        sa = np.where(l1 @ a >= 0, 1, -1)
        c = sa * np.where(l2 @ a >= 0, 1, -1) if self.communicate else np.ones(n, dtype=int)   # THE BIT (A -> B)
        return -sa, np.where(l1 @ b + c * (l2 @ b) >= 0, 1, -1)

    def box(self, alice_axes, bob_axes, n: int, rng: np.random.Generator) -> tuple[Box, float]:
        """Monte Carlo box p(a, b | x, y) (outcome 0 = +1) and the largest binomial SE of its entries."""
        p = np.zeros((2, 2, 2, 2))
        for x, ax in enumerate(alice_axes):
            for y, by in enumerate(bob_axes):
                A, B = self.outcomes(ax, by, n, rng)
                for i, va in enumerate((1, -1)):
                    for j, vb in enumerate((1, -1)):
                        p[i, j, x, y] = np.mean((A == va) & (B == vb))
        tag = "" if self.communicate else ", bit cut"
        return Box(p, f"{self.name}(delta={self.delta:g}{tag})", self.premises, self.channels), float(0.5 / np.sqrt(n))

    def describe(self) -> dict:
        return {"name": self.name, "delta": self.delta, "communicate": self.communicate, "linear": None,
                "premises": list(self.premises), "category": self.category,
                "channels": [c.describe() for c in self.channels],
                "references": ["Toner & Bacon, PRL 91, 187904 (2003)",
                               "Valentini, Phys. Lett. A 156, 5 (1991) (source of the non-equilibrium idea only; "
                               "de Broglie-Bohm theory is NOT implemented)"]}
