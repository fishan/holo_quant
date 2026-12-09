"""Process tensor (quantum comb) of a multi-time process with interventions on a system S.

Process: rho_SE(0) -> A_0 -> E_1 -> A_1 -> E_2 -> ... -> A_{k-1} -> E_k -> Tr_E,
with interventions A_j = CP maps on S (unitaries, channels, instrument branches) and SE maps E_j
(e.g. GKSL propagators of S coupled to an explicit environment).

Choi state (Pollock et al. 2018, PRA 97, 012127; Chiribella, D'Ariano & Perinotti 2009): at slot
j the system is SWAPped with half o_j of a maximally entangled pair |Phi+>_{o_j i_j}; o_j keeps
what the process delivered and i_j is entangled with what is fed back. After the last map the
environment is traced out:

    Upsilon on (o_0, i_0, o_1, i_1, ..., o_{k-1}, i_{k-1}, out),  Upsilon >= 0, Tr Upsilon = 1.

Prediction for ANY interventions (link product; derived in docs/qhkc_sim/ARCHITECTURE.md):

    rho_out = d^k Tr_{o,i} [ (C_0^T (x) ... (x) C_{k-1}^T (x) I_out) Upsilon ],
    C_j = Choi(A_j) on (o_j -> i_j)  (input first, as Channel.choi()).

Markov criterion (Pollock et al. 2018, PRL 120, 040405): the process is Markovian iff Upsilon is a
product over the groups [o_0], [i_0 o_1], ..., [i_{k-1} out]. Memory measure: the total
correlation M = sum_g S(Upsilon_g) - S(Upsilon) (relative entropy to the product of marginals,
which is the closest product state); M = 0 iff Markovian.
Causal-break witness: discard-and-reprepare at slot j; any dependence of later outputs on what was
done before j must have travelled through the environment.

``DilatedProcess.from_scenario`` builds the process of ONE party's system from a whole scenario:
everything else (the other parties' protocols, non-selectively; environments; couplings) is part
of the steps. Comparing these process tensors across the other party's choices tests
multi-time no-signalling: equal Upsilon means no sequence of interventions whatsoever, at the
chosen times, can reveal that choice.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .channels import Channel, replacement
from .correlations import trace_distance
from .dynamics import Lindbladian
from .operators import swap
from .space import Space
from .state import DensityMatrix


class DilatedProcess:
    def __init__(self, initial: DensityMatrix, system: str, steps: Sequence[Channel]) -> None:
        if system not in initial.space:
            raise ValueError(f"system {system!r} not in {initial.space}")
        self.initial, self.system, self.steps = initial, system, list(steps)
        self._superops: list[np.ndarray] | None = None
        self.d = initial.space.dims_of(system)[0]
        for s in self.steps:
            if s.d_in != initial.space.dim or s.d_out != initial.space.dim:
                raise ValueError("every step must act on the whole system + environment space")

    @classmethod
    def from_superoperators(cls, initial: DensityMatrix, system: str, superops: Sequence[np.ndarray],
                            labels: Sequence[str] | None = None) -> "DilatedProcess":
        dim = initial.space.dim
        labels = labels or [f"E{j}" for j in range(len(superops))]
        steps = [Channel.from_superoperator(s, dim, dim, lab) for s, lab in zip(superops, labels)]
        out = cls(initial, system, steps)
        out._superops = [np.asarray(s, dtype=complex) for s in superops]
        return out

    @classmethod
    def from_scenario(cls, scenario, system: str, times: Sequence[float], max_step: float = 1e-2) -> "DilatedProcess":
        """Interventions on ``system`` at times[0..k-1], output at times[k]; step j is the whole
        scenario's non-selective map on [times[j], times[j+1]) (``evolution.segment_superoperator``).
        The initial state is the scenario's initial state, taken to be the state at times[0]."""
        from .evolution import segment_superoperator

        if any(e.time < times[0] for e in scenario.events()):
            raise ValueError("an event precedes the first slot")
        sops = [segment_superoperator(scenario, a, b, max_step=max_step) for a, b in zip(times[:-1], times[1:])]
        return cls.from_superoperators(scenario.initial, system, sops,
                                       [f"S[{a:g},{b:g}]" for a, b in zip(times[:-1], times[1:])])

    @classmethod
    def from_lindbladian(cls, initial: DensityMatrix, system: str, lind: Lindbladian, times: Sequence[float],
                         max_step: float = 1e-2) -> "DilatedProcess":
        """Interventions at times[0], ..., times[k-1]; output at times[k]."""
        dim = initial.space.dim
        sops = [lind.propagator(a, b, max_step) for a, b in zip(times[:-1], times[1:])]
        return cls.from_superoperators(initial, system, sops, [f"E[{a:g},{b:g}]" for a, b in zip(times[:-1], times[1:])])

    @property
    def k(self) -> int:
        return len(self.steps)

    @property
    def names(self) -> tuple[str, ...]:
        return self.initial.space.names

    def superoperators(self) -> list[np.ndarray]:
        if self._superops is None:
            self._superops = [e.superoperator() for e in self.steps]
        return self._superops

    def _step(self, rho: DensityMatrix, j: int) -> DensityMatrix:
        """Step j on the original subsystems (the first factors of rho's space), identity on the rest."""
        dim = self.initial.space.dim
        rest = rho.space.dim // dim
        s = self.superoperators()[j].reshape(dim, dim, dim, dim)                # [i', j', i, j]
        t = rho.matrix.reshape(dim, rest, dim, rest)
        out = np.einsum("abij,iljm->albm", s, t, optimize=True).reshape(rho.space.dim, rho.space.dim)
        return DensityMatrix(out, rho.space, validate=False)

    def output(self, interventions: Sequence[Channel]) -> DensityMatrix:
        """Direct simulation (unnormalised if an intervention is trace decreasing)."""
        if len(interventions) != self.k:
            raise ValueError(f"{self.k} interventions are required")
        rho = self.initial
        for j, a in enumerate(interventions):
            rho = rho.apply_kraus(a.kraus, self.system)
            rho = self._step(rho, j)
        return rho.ptrace(self.system)

    def choi(self) -> DensityMatrix:
        d = self.d
        phi = np.zeros(d * d, dtype=complex)
        for i in range(d):
            phi[i * d + i] = 1 / np.sqrt(d)
        rho = self.initial
        legs = []
        for j in range(self.k):
            pair = DensityMatrix(np.outer(phi, phi.conj()), Space([(f"o{j}", d), (f"i{j}", d)]), validate=False)
            rho = rho.tensor(pair)
            rho = rho.apply_unitary(swap(d), (self.system, f"o{j}"))
            rho = self._step(rho, j)
            legs += [f"o{j}", f"i{j}"]
        return rho.ptrace(legs + [self.system]).rename({self.system: "out"})


def predict(choi: DensityMatrix, interventions: Sequence[Channel]) -> np.ndarray:
    """Link product of the process tensor with the interventions' Choi matrices."""
    k = len(interventions)
    d = choi.space.dims[0]
    n = 2 * k + 1
    t = choi.matrix.reshape((d,) * (2 * n))
    operands = [t, list(range(n)) + list(range(n, 2 * n))]
    for j, a in enumerate(interventions):
        c = a.choi().reshape(d, d, d, d)                                   # [o, i, o', i']
        operands += [c, [2 * j, 2 * j + 1, n + 2 * j, n + 2 * j + 1]]
    out = np.einsum(*operands, [2 * k, n + 2 * k])
    return (d ** k) * out


def groups(k: int) -> list[tuple[str, ...]]:
    g = [("o0",)] + [(f"i{j - 1}", f"o{j}") for j in range(1, k)] + [(f"i{k - 1}", "out")]
    return g


def memory(choi: DensityMatrix, k: int) -> float:
    """Total correlation of Upsilon across the time steps (bits); 0 iff the process is Markovian."""
    return float(sum(choi.ptrace(g).entropy() for g in groups(k)) - choi.entropy())


def markov_product(choi: DensityMatrix, k: int) -> DensityMatrix:
    parts = [choi.ptrace(g) for g in groups(k)]
    out = parts[0]
    for p in parts[1:]:
        out = out.tensor(p)
    return out.permute(choi.space.names)


def causal_break(process: DilatedProcess, early: Sequence[Channel], prepare: np.ndarray, slot: int = 1) -> float:
    """Largest trace distance between outputs that differ only in the intervention at slot 0, with
    a discard-and-reprepare (``prepare``) at ``slot`` and identities elsewhere."""
    if not 1 <= slot < process.k:
        raise ValueError("the causal break must lie strictly between slot 0 and the output")
    d = process.d
    ident = Channel([np.eye(d)], "identity")
    outs = []
    for a in early:
        seq = [a] + [ident] * (process.k - 1)
        seq[slot] = replacement(prepare, d)
        outs.append(process.output(seq))
    return float(max(trace_distance(x, y) for x in outs for y in outs))
