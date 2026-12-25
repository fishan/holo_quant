"""De Broglie-Bohm (pilot-wave) theory of two spin-1/2 particles with Stern-Gerlach magnets.

Bohm 1952; Bohm, Schiller & Tiomno 1955; Bell 1966; Dewdney, Holland & Kyprianidis 1987; Valentini 1991. Units hbar = m = 1.

The state is the four-component wave function psi(r_A, r_B, t) on the six-dimensional configuration space AND the actual
positions (r_A, r_B). psi obeys the two-particle Pauli equation

    i d psi/dt = [ p_A^2/2 + p_B^2/2 - F_A(t) (a.sigma_A)(a.r_A) - F_B(t) (b.sigma_B)(b.r_B) ] psi ,

(magnets along the unit vectors a, b with a linear field and a finite duration), the positions obey the guidance law

    law "convective":    dr_k/dt = Im( psi^+ grad_k psi ) / psi^+ psi
    law "spin_current":  the same + curl_k( psi^+ sigma_k psi ) / ( 2 psi^+ psi )      (non-relativistic limit of Dirac's current)

evaluated at the actual configuration of BOTH particles. Spin is not a property of a particle: the outcome of a measurement is
the side to which the particle is deflected.

Exact solution. For a product of isotropic Gaussian packets (standard deviation sigma0) and any spin state chi the Pauli equation is
solved exactly: with C[s, s'] = <a_s b_s'|chi>,

    psi = sum_ss' C[s, s'] g(r_A - s d_A a) e^{i s p_A a.r_A} g(r_B - s' d_B b) e^{i s' p_B b.r_B} |a_s>|b_s'>  (common phase omitted),

p_k(t), d_k(t) being the classical momentum and displacement given by the magnet, and g the freely spreading packet. Only the
trajectories need numerics. They are integrated in the coordinates x = r / sigma_t, which stay constant for free spreading.

CLASSIFICATION (docs/qhkc_sim_v3/PHYSICS_MODEL_AUDIT.md, sec. 5.2, written before this code). dr_B/dt contains r_A and Alice's
magnet: a nonlocal LAW postulated by the theory, category 3 (channel ``nonlocal_guidance``). In quantum equilibrium
(positions distributed as |psi|^2) it is unobservable and every prediction is that of standard quantum mechanics. Out of
equilibrium -- a second postulate -- Bob's statistics depend on Alice's magnet (theorem of Valentini). Such a signal is a consequence of
these two postulates, a control, and never evidence that entanglement alone transmits information.

``law="local"`` is NOT de Broglie-Bohm theory: each particle is guided by its own reduced density matrix only. It cuts the
channel (an ablation control) and loses the quantum correlations.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..categories import EXPLICIT_CHANNEL, Channel, category_of

LAWS = ("convective", "spin_current", "local")
GUIDANCE = Channel("nonlocal_guidance", "A<->B",
                   "the velocity of each particle is computed from psi(r_A, r_B, t) at the actual position of the other particle, "
                   "so it depends on the other party's magnet", "qhkc_sim.models.bohm:SternGerlachPair.velocity", EXPLICIT_CHANNEL)


@dataclass(frozen=True)
class Magnet:
    """Stern-Gerlach magnet: axis (polar angle theta from z, azimuth phi), switched on at ``start`` for ``duration``;
    ``kick`` is the momentum given to the spin-up component."""

    theta: float
    phi: float = 0.0
    start: float = 0.0
    duration: float = 0.5
    kick: float = 4.0

    def frame(self) -> np.ndarray:
        """Rows: unit vectors u, v, n of the magnet's right-handed frame (n = axis)."""
        ct, st, cp, sp = math.cos(self.theta), math.sin(self.theta), math.cos(self.phi), math.sin(self.phi)
        return np.array([[ct * cp, ct * sp, -st], [-sp, cp, 0.0], [st * cp, st * sp, ct]])

    def spinors(self) -> np.ndarray:
        """Columns: spin up / down along n, with the phases that make <up|sigma_u|down> = 1, <up|sigma_v|down> = -i."""
        c, s, e = math.cos(self.theta / 2), math.sin(self.theta / 2), np.exp(0.5j * self.phi)
        return np.array([[c / e, -s / e], [s * e, c * e]])

    def motion(self, t: float) -> tuple[float, float]:
        """Classical momentum and displacement of the spin-up component at time t."""
        u = min(max(t - self.start, 0.0), self.duration)
        p = self.kick * u / self.duration
        return p, 0.5 * p * u + p * max(t - self.start - self.duration, 0.0)


NO_MAGNET = Magnet(0.0, kick=0.0)


@dataclass
class SternGerlachPair:
    chi: np.ndarray                       # spin state in the basis |z z'>, order ++, +-, -+, --
    alice: Magnet = NO_MAGNET
    bob: Magnet = NO_MAGNET
    law: str = "convective"
    sigma0: float = 1.0
    name: str = "de_broglie_bohm"
    channels: tuple = field(default=(GUIDANCE,))
    linear: bool = True                   # of the wave equation; the ensemble of positions adds the second postulate
    premises: tuple = ("wave function: two-particle Pauli equation, no A-B term in the Hamiltonian",
                       "particles have definite positions, guided by psi at the actual configuration of both particles",
                       "a distribution of initial positions must be postulated: |psi|^2 (equilibrium) or another one")
    references: tuple = ("Bohm, Phys. Rev. 85, 166 and 180 (1952)", "Bohm, Schiller & Tiomno, Nuovo Cim. Suppl. 1, 48 (1955)",
                         "Valentini, Phys. Lett. A 158, 1 (1991); quant-ph/0106098", "Norsen, arXiv:1305.1280")

    def __post_init__(self) -> None:
        if self.law not in LAWS:
            raise ValueError(f"unknown guidance law {self.law!r}; available: {LAWS}")
        chi = np.asarray(self.chi, dtype=complex).reshape(4)
        if abs(np.vdot(chi, chi).real - 1) > 1e-12:
            raise ValueError("the spin state is not normalised")
        self.chi = chi
        self.c = self.alice.spinors().conj().T @ chi.reshape(2, 2) @ self.bob.spinors().conj()
        if self.law == "local":
            self.channels = ()

    @property
    def category(self) -> int:
        return category_of(self.channels)

    # ------------------------------------------------------------------ wave function
    def width(self, t: float) -> float:
        return self.sigma0 * math.sqrt(1 + (t / (2 * self.sigma0 ** 2)) ** 2)

    def spreading(self, t: float) -> float:
        """d log(width) / dt."""
        return t / (4 * self.sigma0 ** 4 + t * t)

    def density(self, qa, qb, t: float) -> np.ndarray:
        """|psi|^2 integrated over the transverse coordinates; qa = a.r_A, qb = b.r_B."""
        w, out = self.width(t), 0.0
        g = lambda q, d: np.exp(-(q - d) ** 2 / (2 * w * w)) / (w * math.sqrt(2 * math.pi))         # noqa: E731
        da, db = self.alice.motion(t)[1], self.bob.motion(t)[1]
        for i, s in enumerate((1, -1)):
            for j, r in enumerate((1, -1)):
                out = out + abs(self.c[i, j]) ** 2 * g(qa, s * da) * g(qb, r * db)
        return out

    # ------------------------------------------------------------------ guidance
    def _axial(self, q: np.ndarray, t: float):
        """q[2, particles]: scaled positions along the two magnets. Returns dq/dt and what the spin current needs."""
        w, prob = self.width(t), np.abs(self.c) ** 2
        slope, kick, hi, lo = [], [], [], []
        for k, m in enumerate((self.alice, self.bob)):
            p, d = m.motion(t)
            slope.append(q[k] * (d / w))                                     # log-weights of up / down: +slope / -slope
            kick.append(p - d * self.spreading(t))
            small = np.exp(-2 * np.abs(slope[k]))
            pos = slope[k] > 0
            hi.append(np.where(pos, 1.0, small))                             # e^{+slope - |slope|}
            lo.append(np.where(pos, small, 1.0))
        if self.law == "local":                                              # each particle sees its own reduced state only
            pa, pb = prob.sum(1), prob.sum(0)
            up = [pa[0] * hi[0] / (pa[0] * hi[0] + pa[1] * lo[0]), pb[0] * hi[1] / (pb[0] * hi[1] + pb[1] * lo[1])]
            rho = None
        else:
            ua, da = prob[0, 0] * hi[1] + prob[0, 1] * lo[1], prob[1, 0] * hi[1] + prob[1, 1] * lo[1]
            rho = hi[0] * ua + lo[0] * da
            up = [hi[0] * ua / rho, (hi[0] * prob[0, 0] + lo[0] * prob[1, 0]) * hi[1] / rho]
        dq = np.stack([kick[k] * (2 * up[k] - 1) / w for k in (0, 1)])
        return dq, up, kick, slope, hi, lo, rho, w

    def velocity(self, x: np.ndarray, t: float) -> np.ndarray:
        """dx/dt for scaled positions x[particles, 2, 3]: components (u, v, n) of A's and B's magnet frame."""
        dq, up, kick, slope, hi, lo, rho, w = self._axial(x[:, :, 2].T, t)
        out = np.zeros_like(x)
        out[:, :, 2] = dq.T
        if self.law == "spin_current":
            for k, c in ((0, self.c), (1, self.c.T)):
                own = np.exp(-np.abs(slope[k]))                              # weights are relative to e^{|slope_A| + |slope_B|}
                far = (np.conj(c[0, 0]) * c[1, 0] * hi[1 - k] + np.conj(c[0, 1]) * c[1, 1] * lo[1 - k]) * own / rho
                self._add_spin_current(out[:, k], x[:, k], far, kick[k], 2 * up[k] - 1, w)
        return out

    @staticmethod
    def _add_spin_current(out, x, far, kick, s_n, w):
        """curl(S) / (2 rho) for S = psi^+ sigma psi of one particle, in its magnet frame; all lengths in units of w."""
        u, v, q = x[:, 0], x[:, 1], x[:, 2]
        dchi = -2 * kick * w                                                 # d/dq of the relative phase of down and up
        z = far * np.exp(1j * dchi * q)
        s_u, s_v = 2 * z.real, 2 * z.imag
        dn_u, dn_v = -q * s_u - dchi * s_v, -q * s_v + dchi * s_u            # d/dq of S_u, S_v (envelope and phase)
        f = 1 / (2 * w * w)
        out[:, 0] += f * (-v * s_n - dn_v)
        out[:, 1] += f * (dn_u + u * s_n)
        out[:, 2] += f * (-u * s_v + v * s_u)

    # ------------------------------------------------------------------ ensembles and trajectories
    def to_frames(self, r: np.ndarray) -> np.ndarray:
        """Initial laboratory positions r[particles, 2, 3] (x, y, z), units of sigma0, to the magnets' frames."""
        return np.stack([r[:, 0] @ self.alice.frame().T, r[:, 1] @ self.bob.frame().T], axis=1)

    def run(self, r0: np.ndarray, t_end: float, dt: float = 0.02, snapshots=(), settle: float = 3.0, coarse: float = 0.25) -> dict:
        """RK4 trajectories from laboratory positions r0; steps are aligned with the switching times of the magnets.

        Step dt from the start of a magnet until ``settle`` after its end (packets overlap), step ``coarse`` elsewhere."""
        on = [(g.start, g.start + g.duration + settle) for g in (self.alice, self.bob) if g.kick]
        marks = sorted({0.0, float(t_end), *map(float, snapshots),
                        *(m for g in (self.alice, self.bob) if g.kick for m in (g.start, g.start + g.duration, g.start + g.duration + settle) if 0 < m < t_end)})
        x0, saved = self.to_frames(np.asarray(r0, dtype=float)), {}
        full = self.law == "spin_current"                                   # otherwise only the motion along the magnets is non-trivial
        y = x0 if full else x0[:, :, 2].T.copy()
        rate = self.velocity if full else (lambda q, t: self._axial(q, t)[0])

        def positions():
            if full:
                return y.copy()
            x = x0.copy()
            x[:, :, 2] = y.T
            return x

        want = set(map(float, snapshots))
        if 0.0 in want:
            saved[0.0] = positions()
        for a, b in zip(marks[:-1], marks[1:]):
            n = max(1, math.ceil((b - a) / (dt if any(x <= a < y for x, y in on) else coarse) - 1e-9))
            h = (b - a) / n
            for i in range(n):
                t = a + i * h
                k1 = rate(y, t)
                k2 = rate(y + 0.5 * h * k1, t + 0.5 * h)
                k3 = rate(y + 0.5 * h * k2, t + 0.5 * h)
                k4 = rate(y + h * k3, t + h)
                y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if b in want:
                saved[b] = positions()
        x = positions()
        return {"x": x, "outcomes": np.where(x[:, :, 2] > 0, 1, -1), "snapshots": saved}

    def describe(self) -> dict:
        return {"name": self.name, "law": self.law, "category": self.category, "premises": list(self.premises),
                "references": list(self.references), "channels": [c.describe() for c in self.channels]}


def ensemble(n: int, rng: np.random.Generator, shift_a=(0, 0, 0), shift_b=(0, 0, 0), scale: float = 1.0) -> np.ndarray:
    """Initial positions (units of sigma0): Gaussian of width ``scale`` displaced by the given laboratory vectors.
    Zero shifts and scale 1 give quantum equilibrium, anything else a nonequilibrium ensemble."""
    r = scale * rng.normal(size=(n, 2, 3))
    r[:, 0] += np.asarray(shift_a, dtype=float)
    r[:, 1] += np.asarray(shift_b, dtype=float)
    return r
