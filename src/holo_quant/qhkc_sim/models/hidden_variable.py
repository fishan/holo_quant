"""Toner–Bacon hidden-variable model of the singlet, in and out of "equilibrium".

Toner & Bacon (PRL 91, 187904, 2003): shared lambda = (l1, l2), independent and uniform on the
unit sphere; Alice (axis a) and Bob (axis b) output

    A = -sgn(a.l1),   c = sgn(a.l1) sgn(a.l2)   (ONE classical bit sent from Alice to Bob),
    B = sgn(b.(l1 + c l2)),

which reproduces the singlet exactly: <A> = <B> = 0, <AB> = -a.b. The bit c depends on Alice's
setting, so the model contains a non-local channel by construction; with the equilibrium
distribution it is invisible in Bob's marginal.

Non-equilibrium (assumption, in the spirit of Valentini 1991 for de Broglie–Bohm): l1 distributed
with density (1 + delta l1.u) / (4 pi) for a unit vector u, |delta| <= 1. Then Bob's marginal
depends on Alice's axis (signalling), while the correlator -a.b is unchanged -- computed here by
Monte Carlo, not assumed. delta = 0 is the equilibrium model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gpt import Box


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

    @property
    def premises(self) -> tuple[str, ...]:
        out = ("hidden variables l1, l2 on the sphere fix both outcomes deterministically",
               "one classical bit c = sgn(a.l1) sgn(a.l2) is sent from Alice to Bob per pair "
               "(a non-local channel built into the model)")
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
        c = sa * np.where(l2 @ a >= 0, 1, -1)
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
        return Box(p, f"{self.name}(delta={self.delta:g})", self.premises), float(0.5 / np.sqrt(n))

    def describe(self) -> dict:
        return {"name": self.name, "delta": self.delta, "linear": None, "premises": list(self.premises),
                "references": ["Toner & Bacon, PRL 91, 187904 (2003)", "Valentini, Phys. Lett. A 156, 5 (1991)"]}
