"""R2-MC: quantum-jump unravelling of the same scenarios (Dalibard, Castin & Moelmer 1992; Carmichael 1993).

Each trajectory is a normalised state vector. Between jumps it evolves with H_eff = H - i/2 sum g L^+L; a
jump happens when the squared norm falls to a uniform random number r (waiting-time method, no
first-order time-step error). The waiting time is found by binary descent over 2^-k fractions of the
segment, simultaneously for all trajectories; the resolution is 2^-LEVELS of a segment.
Events: an outcome and a Kraus operator are drawn with probability ||K psi||^2.

The ensemble mean of |psi><psi| estimates the unconditional state; the statistical error is estimated
from the sample. Only piecewise-constant coefficients are supported.
"""
from __future__ import annotations

from math import prod

import numpy as np
from scipy.linalg import expm

from . import spec as S
from .engine_dilation import DilationEngine

LEVELS = 26


def _norm2(psi: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->j", psi.conj(), psi).real


def _choose(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One index per column, with probability proportional to the column's weights."""
    c = np.cumsum(weights, axis=0)
    u = rng.random(weights.shape[1]) * c[-1]
    return np.minimum((u[None, :] >= c).sum(axis=0), weights.shape[0] - 1)


class TrajectoryEngine(DilationEngine):
    name = "R2_trajectories"

    def __init__(self, spec: dict, n: int, seed: int) -> None:
        super().__init__(spec)
        if any(S.coef_smooth(c) for c, _ in self.hterms):
            raise S.SpecError("trajectories support piecewise-constant coefficients only")
        self.n, self.rng = int(n), np.random.default_rng(seed)

    def _sample_initial(self) -> np.ndarray:
        m = self._initial()                                   # rho0 = sum of outer products of the columns
        k = _choose(np.repeat(_norm2(m)[:, None], self.n, axis=1), self.rng)
        psi = m[:, k]
        return psi / np.sqrt(_norm2(psi))

    def _segment(self, psi: np.ndarray, r: np.ndarray, a: float, b: float):
        """Evolve [a, b]; ``r`` is each trajectory's remaining norm threshold (relative to norm 1)."""
        mid = 0.5 * (a + b)
        jumps = self._jumps(mid)
        heff = self._h(mid) - 0.5j * sum((g * (l.conj().T @ l) for g, l in jumps), np.zeros((self.D, self.D)))
        unit = 2 ** LEVELS
        v = [expm(-1j * heff * (b - a) * 2.0 ** (k - LEVELS)) for k in range(LEVELS + 1)]     # v[k]: 2^k ticks
        left = np.full(self.n, unit, dtype=np.int64)
        active = np.arange(self.n)
        while active.size:
            phi, rem, thr = psi[:, active], left[active], r[active]
            for k in range(LEVELS, -1, -1):
                ok = rem >= 2 ** k
                if not ok.any():
                    continue
                trial = v[k] @ phi
                ok &= _norm2(trial) > thr
                phi = np.where(ok, trial, phi)
                rem = np.where(ok, rem - 2 ** k, rem)
            done = rem == 0
            n2 = _norm2(phi)
            psi[:, active] = phi / np.sqrt(n2)
            r[active] = np.minimum(thr / n2, 1.0)
            left[active] = rem
            hit = active[~done]                               # threshold reached inside the segment: jump
            if hit.size:
                cand = np.stack([np.sqrt(g) * (l @ psi[:, hit]) for g, l in jumps])
                w = np.einsum("kij,kij->kj", cand.conj(), cand).real
                new = cand[_choose(w, self.rng), :, np.arange(hit.size)].T
                psi[:, hit] = new / np.sqrt(_norm2(new))
                r[hit] = self.rng.random(hit.size)
            active = hit
        return psi, r

    def _sampled_event(self, psi: np.ndarray, ev) -> np.ndarray:
        cand = np.stack([k @ psi for br in ev["_kraus"] for k in br])
        w = np.einsum("kij,kij->kj", cand.conj(), cand).real
        new = cand[_choose(w, self.rng), :, np.arange(self.n)].T
        return new / np.sqrt(_norm2(new))

    def _reduced_samples(self, psi: np.ndarray, sub) -> np.ndarray:
        ax = self.ax(sub)
        rest = [i for i in range(len(self.dims)) if i not in ax]
        dk = prod(self.dims[i] for i in ax)
        t = np.transpose(psi.reshape(self.dims + [self.n]), ax + rest + [len(self.dims)]).reshape(dk, -1, self.n)
        return np.einsum("arn,brn->abn", t, t.conj())

    def estimate(self, subsets) -> dict:
        """{subset: {"mean", "sem_re", "sem_im"}} per output time."""
        times = [float(t) for t in self.spec["times"]]
        psi = self._sample_initial()
        r = self.rng.random(self.n)
        t_now, snaps = times[0], {}
        for t in S.timeline(self.spec):
            if t > t_now:
                psi, r = self._segment(psi, r, t_now, t)
                t_now = t
            for ev in (e for e in self.events if float(e["time"]) == t):
                psi = self._sampled_event(psi, ev)
            if t in set(times):
                snap = {}
                for sub in subsets:
                    x = self._reduced_samples(psi, sub)
                    snap[",".join(sub)] = {"mean": x.mean(axis=-1), "sem_re": x.real.std(axis=-1, ddof=1) / np.sqrt(self.n),
                                           "sem_im": x.imag.std(axis=-1, ddof=1) / np.sqrt(self.n)}
                snaps[t] = snap
        return {"times": times, "n": self.n, "states": [snaps[t] for t in times]}
