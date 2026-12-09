"""Scenario executor: GKSL evolution between events, instantaneous operations at event times.

A Scenario = initial state (on all subsystems, environments included) + party protocols + base
Hamiltonian / dissipators + couplings + environment models. Nothing in the executor depends on
who the parties are: the same code runs whether or not the physics lets Alice influence Bob.

* ``run``       : non-selective evolution (an instrument acts as its outcome-forgetting channel);
                  the state at a requested time t includes every event with time <= t.
* ``histories`` : selective evolution -- the exact tree of instrument outcomes with probabilities
                  and conditional states (exponential in the number of multi-outcome events);
                  ``history_trajectory`` gives that tree at every requested time.
* ``segment_superoperator`` : the non-selective map of the whole scenario between two times
                  (used to build process tensors of one party with the other parties' events inside).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from .dynamics import Hamiltonian, Lindbladian
from .environment import EnvironmentModel
from .interaction import Coupling, Protocol, TimedOperation
from .linalg import embed
from .space import as_names
from .state import DensityMatrix


@dataclass
class Scenario:
    initial: DensityMatrix
    protocols: Sequence[Protocol] = ()
    hamiltonian: Sequence[tuple] = ()            # (coef, op, on[, breakpoints, label])
    dissipators: Sequence[tuple] = ()            # (rate, op, on)
    couplings: Sequence[Coupling] = ()
    environments: Sequence[EnvironmentModel] = ()
    label: str = "scenario"

    def __post_init__(self) -> None:
        names = set(self.initial.space.names)
        for env in self.environments:
            for item in env.items:
                if item[0] not in names:
                    raise ValueError(f"environment subsystem {item[0]!r} missing from the initial state")
        for p in self.protocols:
            p.check_locality()

    @property
    def space(self):
        return self.initial.space

    def nonlocal_elements(self) -> list[str]:
        """Physical channels between parties present in the model: labelled couplings and shared
        environments, plus every OTHER multi-subsystem term that connects different parties'
        subsystems (found from the dynamics by ``party_connections``; audit 2026-12 -- before it,
        an A-B term placed in ``hamiltonian`` / ``dissipators`` would not have been flagged)."""
        labelled = [c.label for c in self.couplings] + [e.label for e in self.environments if e.shared]
        # parties connected through UNLABELLED terms alone (local environments next to a labelled coupling
        # are not reported: they connect nothing by themselves)
        extra = [f"unlabelled:{src}" for conn in self.party_connections(labelled=False) for src in conn["via"]]
        return labelled + sorted(set(extra))

    def physical_links(self) -> list[tuple[str, tuple[str, ...]]]:
        """(source, subsystems) of every term of the dynamics acting on more than one subsystem."""
        out = []

        def add(src, on):
            names = as_names(on)
            if len(set(names)) > 1:
                out.append((src, tuple(names)))

        for i, t in enumerate(self.hamiltonian):
            add(f"hamiltonian[{i}]" + (f":{t[4]}" if len(t) > 4 else ""), t[2])
        for i, d in enumerate(self.dissipators):
            add(f"dissipator[{i}]", d[2])
        for c in self.couplings:
            for t in c.terms:
                add(f"coupling:{c.label}", t[2])
        for e in self.environments:
            src = f"shared_environment:{e.label}" if e.shared else f"environment:{e.label}"
            for t in e.terms:
                add(src, t[2])
            for d in e.dissipators:
                add(src, d[2])
        for p in self.protocols:                      # local by check_locality; listed for completeness
            for t in list(p.hamiltonian) + list(p.dissipators):
                add(f"protocol:{p.party}", t[2])
            for pulse, on in p.pulses:
                add(f"protocol:{p.party}", on)
        return out

    def party_connections(self, labelled: bool = True) -> list[dict]:
        """Connected components of the interaction graph (subsystems = nodes, multi-subsystem terms
        = edges) that contain subsystems of two or more parties. Entanglement of the initial state
        is NOT an edge: only dynamics can carry a signal. ``labelled=False``: ignore the labelled
        couplings and shared environments (finds paths made of unlabelled terms only)."""
        parent: dict[str, str] = {n: n for n in self.space.names}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        links = self.physical_links()
        if not labelled:
            links = [(src, on) for src, on in links if not src.startswith(("coupling:", "shared_environment:"))]
        for _, on in links:
            for n in on[1:]:
                parent[find(n)] = find(on[0])
        owner = {s: p.party for p in self.protocols for s in p.subsystems}
        comps: dict[str, dict] = {}
        for n in self.space.names:
            comps.setdefault(find(n), {"subsystems": [], "parties": set(), "via": set()})
            comps[find(n)]["subsystems"].append(n)
            if n in owner:
                comps[find(n)]["parties"].add(owner[n])
        for src, on in links:
            comps[find(on[0])]["via"].add(src)
        return [{"subsystems": c["subsystems"], "parties": sorted(c["parties"]), "via": sorted(c["via"])}
                for c in comps.values() if len(c["parties"]) > 1]

    def channels(self):
        """Category-2 channels (``categories.Channel``) found from the dynamics."""
        from .categories import PHYSICAL_INTERACTION, Channel

        return [Channel("physical_interaction", "A<->B" if len(c["parties"]) == 2 else "<->".join(c["parties"]),
                        f"multi-subsystem terms connecting {c['subsystems']}: {', '.join(c['via'])}",
                        "evolution:Scenario.party_connections", PHYSICAL_INTERACTION)
                for c in self.party_connections()]

    def hamiltonian_operator(self) -> Hamiltonian:
        h = Hamiltonian(self.space)
        for t in self.hamiltonian:
            h.add(*t)
        for p in self.protocols:
            for t in p.terms():
                h.add(*t)
        for c in self.couplings:
            for t in c.terms:
                h.add(*t)
        for e in self.environments:
            for t in e.terms:
                h.add(*t)
        return h

    def lindbladian(self) -> Lindbladian:
        diss = (list(self.dissipators) + [d for e in self.environments for d in e.dissipators]
                + [d for p in self.protocols for d in p.dissipators])
        return Lindbladian(self.hamiltonian_operator(), diss)

    def events(self) -> list[TimedOperation]:
        evs = [e for p in self.protocols for e in p.events()]
        return sorted(evs, key=lambda e: e.time)

    def with_protocol(self, protocol: Protocol) -> "Scenario":
        """Same scenario with the protocol of ``protocol.party`` replaced (other parties unchanged)."""
        others = [p for p in self.protocols if p.party != protocol.party]
        return replace(self, protocols=others + [protocol])

    def with_initial(self, initial: DensityMatrix) -> "Scenario":
        return replace(self, initial=initial)


@dataclass
class Trajectory:
    times: list[float]
    states: list[DensityMatrix]

    def reduced(self, keep) -> list[DensityMatrix]:
        return [s.ptrace(keep) for s in self.states]


def _timeline(times: Sequence[float], events: Sequence[TimedOperation]) -> list[float]:
    return sorted(set(float(t) for t in times) | {float(e.time) for e in events})


def run(scenario: Scenario, times: Sequence[float], *, max_step: float = 1e-2) -> Trajectory:
    times = [float(t) for t in times]
    events = scenario.events()
    if events and events[0].time < times[0]:
        raise ValueError("an event precedes the first requested time")
    lind = scenario.lindbladian()
    want = set(times)
    d = scenario.space.dim
    t_now, v = times[0], scenario.initial.matrix.reshape(-1)
    states = {}
    for t in _timeline(times, events):
        if t > t_now:
            v = lind.propagator(t_now, t, max_step) @ v
            t_now = t
        rho = DensityMatrix(v.reshape(d, d), scenario.space, validate=False)
        for e in (e for e in events if e.time == t):
            rho = rho.apply_channel(e.instrument().channel(), e.on)
        v = rho.matrix.reshape(-1)
        if t in want:
            states[t] = rho
    return Trajectory(times, [states[t] for t in times])


@dataclass
class Branch:
    outcomes: tuple          # ((time, party, label, outcome index), ...)
    probability: float
    state: DensityMatrix     # normalised conditional state


def _finalize(branches, space) -> list[Branch]:
    d = space.dim
    out = []
    for o, v in branches:
        m = v.reshape(d, d)
        p = float(np.trace(m).real)
        out.append(Branch(o, p, DensityMatrix(m / p, space, validate=False)))
    return out


def history_trajectory(scenario: Scenario, times: Sequence[float], *, max_step: float = 1e-2,
                       prune: float = 1e-14) -> list[list[Branch]]:
    """The exact outcome tree at every requested time (the branches at t include every event with
    time <= t). One pass: propagators between consecutive timeline points are computed once."""
    times = [float(t) for t in times]
    if list(sorted(times)) != times:
        raise ValueError("times must be non-decreasing")
    events = [e for e in scenario.events() if e.time <= times[-1]]
    if events and events[0].time < times[0]:
        raise ValueError("an event precedes the first requested time")
    lind = scenario.lindbladian()
    d = scenario.space.dim
    want = set(times)
    branches = [((), scenario.initial.matrix.reshape(-1))]
    t_now = times[0]
    snaps: dict[float, list[Branch]] = {}
    for t in _timeline(times, events):
        if t > t_now:
            p = lind.propagator(t_now, t, max_step)
            branches = [(o, p @ v) for o, v in branches]
            t_now = t
        for e in (e for e in events if e.time == t):
            inst = e.instrument()
            new = []
            for o, v in branches:
                rho = DensityMatrix(v.reshape(d, d), scenario.space, validate=False)
                for k in range(inst.n_outcomes):
                    w = inst.branch_state(rho, k, e.on)
                    if w.trace() > prune:
                        lab = (e.time, e.party, e.label or inst.name, k) if inst.n_outcomes > 1 else None
                        new.append((o + ((lab,) if lab else ()), w.matrix.reshape(-1)))
            branches = new
        if t in want:
            snaps[t] = _finalize(branches, scenario.space)
    return [snaps[t] for t in times]


def histories(scenario: Scenario, t_end: float, *, t_start: float = 0.0, max_step: float = 1e-2,
              prune: float = 1e-14) -> list[Branch]:
    """Every outcome history of the multi-outcome events up to t_end (exact branches)."""
    return history_trajectory(scenario, [t_start, t_end], max_step=max_step, prune=prune)[-1]


def average(branches: Sequence[Branch]) -> DensityMatrix:
    """The non-selective state sum_h p_h rho_h."""
    m = sum(b.probability * b.state.matrix for b in branches)
    return DensityMatrix(m, branches[0].state.space, validate=False)


def conditional(branches: Sequence[Branch], party: str) -> dict[tuple, tuple[float, DensityMatrix]]:
    """{record of ``party``: (probability, state conditioned on that record)}; other parties'
    outcomes are averaged over (they are not known to whoever conditions on ``party``)."""
    acc: dict[tuple, list] = {}
    for b in branches:
        key = tuple(o[3] for o in b.outcomes if o[1] == party)
        p, m = acc.get(key, (0.0, 0.0))
        acc[key] = (p + b.probability, m + b.probability * b.state.matrix)
    space = branches[0].state.space
    return {k: (p, DensityMatrix(m / p, space, validate=False)) for k, (p, m) in acc.items()}


def event_superoperator(event: TimedOperation, space) -> np.ndarray:
    """Superoperator (row-major vec) of an event's non-selective channel on the whole space."""
    out = np.zeros((space.dim ** 2,) * 2, dtype=complex)
    for k in event.instrument().channel().kraus:
        big = embed(k, space, event.on)
        out += np.kron(big, big.conj())
    return out


def segment_superoperator(scenario: Scenario, t_a: float, t_b: float, *, max_step: float = 1e-2) -> np.ndarray:
    """Non-selective map of the whole scenario from t_a to t_b: events with t_a <= time < t_b are
    applied at their times (events at t_a come right after the state is handed over at t_a)."""
    lind = scenario.lindbladian()
    events = [e for e in scenario.events() if t_a <= e.time < t_b]
    s = np.eye(scenario.space.dim ** 2, dtype=complex)
    t_now = float(t_a)
    for t in sorted({float(e.time) for e in events}):
        s = lind.propagator(t_now, t, max_step) @ s
        t_now = t
        for e in (e for e in events if e.time == t):
            s = event_superoperator(e, scenario.space) @ s
    return lind.propagator(t_now, float(t_b), max_step) @ s


def outcome_law(branches: Sequence[Branch], party: str | None = None) -> dict[tuple, float]:
    """Marginal law of the outcome records (of one party, or of all)."""
    law: dict[tuple, float] = {}
    for b in branches:
        key = tuple(o[3] for o in b.outcomes if party is None or o[1] == party)
        law[key] = law.get(key, 0.0) + b.probability
    return law


def add_environment(state: DensityMatrix, env: EnvironmentModel) -> DensityMatrix:
    """state (x) vacuum of the environment's subsystems."""
    return state.tensor(env.vacuum())


def ensure_names(state: DensityMatrix, names) -> None:
    missing = [n for n in as_names(names) if n not in state.space]
    if missing:
        raise ValueError(f"subsystems {missing} missing from the state")
