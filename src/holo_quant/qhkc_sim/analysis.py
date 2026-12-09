"""Alice -> Bob analysis (CorrelationAnalyzer of the architecture): what changes, where, and for whom.

For a base scenario, a set of one party's actions (Protocols) and a reference action, a physical
model gives the exact outcome tree at every analysis time; from it this module computes, for each
action against the reference, SEPARATE quantities (task section 4):

    d_full       trace distance of the whole state (parties + environments)
    d_ab         ... of the joint state of the two parties' qubits           -> "joint state changed"
    d_alice      ... of Alice's reduced state
    d_bob        ... of Bob's reduced state                                    -> "Bob's local state changed"
    bob_tv       total-variation distance of Bob's outcome law, for every measurement in his catalog
                 (and their max)                                              -> "Bob's statistics changed"
    helstrom     (1 + d_bob) / 2: best single-shot probability of telling the action from the
                 reference from Bob's system alone, over ALL measurements Bob could make
                 (Helstrom 1976); 1/2 = no information without a classical channel
    readout_tv   max TV of the JOINT outcome law p(a, b | x, y) over Pauli settings x, y of both
                 parties                                                      -> "correlations changed"
    d_T, d_chsh, d_mi, d_concurrence  changes of the correlation tensor, max CHSH (Horodecki),
                 quantum mutual information and concurrence
    record_info  max over Bob's catalog of the classical mutual information between the acting
                 party's outcome record and Bob's outcome                     -> "visible only jointly"
    steering     sum_a p(a) D(rho_B|a, rho_B): how much Bob's state conditioned on the record
                 differs from his unconditioned state (not accessible to Bob without the record)
    consistency  || sum_a p(a) rho_B|a - rho_B ||  (numerical check of the decomposition)

Nothing here assumes no-signalling: if a model or a physical channel changes rho_B, d_bob and
bob_tv show it, and the classification states whether the scenario contains a flagged
non-local element (coupling, shared environment) that explains it.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np

from .channels import Instrument
from .correlations import (bloch_vector, chsh_max, classical_mutual_information, concurrence, correlation_tensor,
                           entropy, mutual_information, trace_distance)
from .evolution import Branch, Scenario, average, conditional
from .interaction import Protocol, TimedOperation
from .measurement import pauli_measurement, sic, trine, weak
from .models.base import PhysicalModel
from .models.standard import StandardQM
from .process_tensor import DilatedProcess
from .space import as_names
from .state import DensityMatrix
from .states import product

DEFAULT_TOL = 1e-9
PAULI_SETTINGS = ("x", "y", "z")


def bob_catalog() -> dict[str, Instrument]:
    """Measurements Bob may make: Pauli axes, two oblique axes, a weak measurement, trine and SIC
    (the SIC is informationally complete: equal SIC statistics imply equal rho_B)."""
    s = 1 / np.sqrt(2)
    out = {f"pauli_{a}": pauli_measurement(a) for a in PAULI_SETTINGS}
    out["axis_xz45"] = pauli_measurement((s, 0.0, s))
    out["axis_111"] = pauli_measurement((1.0, 1.0, 1.0))
    out["weak_z_0.3"] = weak("z", 0.3)
    out["trine"] = trine()
    out["sic"] = sic()
    return out


@dataclass
class Snapshot:
    time: float
    branches: list[Branch]
    state: DensityMatrix                 # non-selective state on the whole space
    records: dict                        # acting party's record -> (p, conditional whole state)


def _tv(p, q) -> float:
    return float(0.5 * np.sum(np.abs(np.asarray(p) - np.asarray(q))))


def holevo(states: Sequence[DensityMatrix], weights: Sequence[float] | None = None) -> float:
    """chi = S(sum p_i rho_i) - sum p_i S(rho_i) (bits): the most classical information per system
    an ensemble can carry (Holevo 1973)."""
    w = np.full(len(states), 1 / len(states)) if weights is None else np.asarray(weights, dtype=float)
    avg = sum(wi * s.matrix for wi, s in zip(w, states))
    return float(entropy(avg) - sum(wi * entropy(s) for wi, s in zip(w, states)))


def product_of_marginals(state: DensityMatrix) -> DensityMatrix:
    """Control state: same single-subsystem marginals, no correlations at all."""
    return product(*[state.ptrace(n) for n in state.space.names])


def mirror(protocol: Protocol, mapping: Mapping[str, str], party: str) -> Protocol:
    """The same physical action performed by another party on its own subsystems (sensitivity
    control: the analyser must see it in that party's local state)."""
    m = lambda on: tuple(mapping.get(n, n) for n in as_names(on))           # noqa: E731
    ops = [TimedOperation(o.time, o.operation, m(o.on), party, o.label) for o in protocol.operations]
    ham = [(t[0], t[1], m(t[2])) + tuple(t[3:]) for t in protocol.hamiltonian]
    diss = [(t[0], t[1], m(t[2])) + tuple(t[3:]) for t in protocol.dissipators]
    return Protocol(party, m(protocol.subsystems), [(p, m(on)) for p, on in protocol.pulses], ops, ham, diss,
                    protocol.label)


class AliceBobStudy:
    def __init__(self, scenario: Scenario, actions: Mapping[str, Protocol], *, reference: str,
                 times: Sequence[float], alice: str = "A", bob: str = "B", observer: str | None = None,
                 bob_measurements: Mapping[str, Instrument] | None = None, model: PhysicalModel | None = None,
                 max_step: float = 1e-2, tol: float = DEFAULT_TOL, label: str = "study") -> None:
        if reference not in actions:
            raise ValueError("the reference must be one of the actions")
        parties = {p.party for p in actions.values()}
        if len(parties) != 1:
            raise ValueError("all compared actions must belong to one party")
        self.acting = parties.pop()
        self.scenario, self.actions, self.reference = scenario, dict(actions), reference
        self.times = [float(t) for t in times]
        self.alice, self.bob = alice, bob
        self.observer = observer or bob                  # whose local statistics are examined
        self.catalog = dict(bob_measurements or bob_catalog())
        self.model = model or StandardQM()
        self.max_step, self.tol, self.label = max_step, float(tol), label
        self._cache: dict[str, list[Snapshot]] = {}
        self._readout = {(x, y): (pauli_measurement(x), pauli_measurement(y))
                         for x in PAULI_SETTINGS for y in PAULI_SETTINGS}

    # ------------------------------------------------------------------ exact trees
    def scenario_for(self, name: str) -> Scenario:
        return replace(self.scenario.with_protocol(self.actions[name]), label=f"{self.scenario.label}:{name}")

    def snapshots(self, name: str) -> list[Snapshot]:
        if name not in self._cache:
            trees = self.model.branches(self.scenario_for(name), self.times, max_step=self.max_step)
            self._cache[name] = [Snapshot(t, br, average(br), conditional(br, self.acting))
                                 for t, br in zip(self.times, trees)]
        return self._cache[name]

    # ------------------------------------------------------------------ per-state quantities
    def _observer_law(self, rho_obs: DensityMatrix) -> dict[str, np.ndarray]:
        return {k: inst.probabilities(rho_obs) for k, inst in self.catalog.items()}

    def _joint_readout(self, rho_ab: DensityMatrix) -> dict[tuple, np.ndarray]:
        sub = rho_ab.matrix
        out = {}
        for key, (ia, ib) in self._readout.items():
            out[key] = np.array([[float(np.real(np.trace(np.kron(ea, eb) @ sub))) for eb in ib.effects()]
                                 for ea in ia.effects()])
        return out

    def describe_state(self, snap: Snapshot) -> dict:
        a, b = self.alice, self.bob
        ab = snap.state.ptrace((a, b))
        out = {"t": snap.time, "chsh_max": chsh_max(ab, a, b), "mutual_information": mutual_information(ab, a, b),
               "correlation_tensor": correlation_tensor(ab, a, b).round(12).tolist(),
               "n_branches": len(snap.branches), "n_records": len(snap.records)}
        if ab.space.dims == (2, 2):
            out["concurrence"] = concurrence(ab, a, b)
        out["alice_bloch"] = bloch_vector(ab, a).round(12).tolist()
        out["bob_bloch"] = bloch_vector(ab, b).round(12).tolist()
        out["purity_ab"] = ab.purity()
        return out

    def _record_quantities(self, snap: Snapshot) -> dict:
        """What is visible only when the acting party's record is compared with the observer's results."""
        obs = self.observer
        rho_obs = snap.state.ptrace(obs)
        recs = list(snap.records.items())
        if len(recs) <= 1:
            return {"record_info": 0.0, "record_info_by_meas": {}, "steering": 0.0, "steering_max": 0.0,
                    "record_holevo": 0.0, "consistency": 0.0}
        cond = [(p, s.ptrace(obs)) for _, (p, s) in recs]
        info = {}
        for k, inst in self.catalog.items():
            table = np.array([p * inst.probabilities(r) for p, r in cond])
            info[k] = classical_mutual_information(table)
        mix = sum(p * r.matrix for p, r in cond)
        dists = [trace_distance(r, rho_obs) for _, r in cond]
        return {"record_info": max(info.values()), "record_info_by_meas": info,
                "steering": float(sum(p * d for (p, _), d in zip(cond, dists))), "steering_max": max(dists),
                "record_holevo": holevo([r for _, r in cond], [p for p, _ in cond]),
                "consistency": trace_distance(mix, rho_obs.matrix)}

    # ------------------------------------------------------------------ comparison
    def compare(self, name: str) -> list[dict]:
        a, b, obs = self.alice, self.bob, self.observer
        rows = []
        for snap, ref in zip(self.snapshots(name), self.snapshots(self.reference)):
            ab, ab0 = snap.state.ptrace((a, b)), ref.state.ptrace((a, b))
            ro, ro0 = snap.state.ptrace(obs), ref.state.ptrace(obs)
            law, law0 = self._observer_law(ro), self._observer_law(ro0)
            jr, jr0 = self._joint_readout(ab), self._joint_readout(ab0)
            tv = {k: _tv(law[k], law0[k]) for k in law}
            row = {"t": snap.time,
                   "d_full": trace_distance(snap.state, ref.state),
                   "d_ab": trace_distance(ab, ab0),
                   "d_alice": trace_distance(ab.ptrace(a), ab0.ptrace(a)),
                   "d_bob": trace_distance(ab.ptrace(b), ab0.ptrace(b)),
                   "d_observer": trace_distance(ro, ro0),
                   "observer_tv": tv, "observer_tv_max": max(tv.values()),
                   "helstrom": 0.5 * (1 + trace_distance(ro, ro0)),
                   "readout_tv": max(_tv(jr[k], jr0[k]) for k in jr),
                   "d_T": float(np.linalg.norm(correlation_tensor(ab, a, b) - correlation_tensor(ab0, a, b))),
                   "d_chsh": chsh_max(ab, a, b) - chsh_max(ab0, a, b),
                   "d_mi": mutual_information(ab, a, b) - mutual_information(ab0, a, b)}
            if ab.space.dims == (2, 2):
                row["d_concurrence"] = concurrence(ab, a, b) - concurrence(ab0, a, b)
            row.update(self._record_quantities(snap))
            rows.append(row)
        return rows

    def classify(self, rows: Sequence[dict]) -> dict:
        tol = self.tol
        mx = lambda key: max(abs(r.get(key, 0.0)) for r in rows)                 # noqa: E731
        corr = max(mx("d_T"), mx("d_chsh"), mx("d_mi"), mx("d_concurrence"), mx("readout_tv"))
        flags = {"joint_state_changed": mx("d_full") > tol,
                 "ab_state_changed": mx("d_ab") > tol,
                 "acting_local_state_changed": mx("d_alice" if self.acting != self.bob else "d_bob") > tol,
                 "observer_state_changed": mx("d_observer") > tol,
                 "observer_statistics_changed": mx("observer_tv_max") > tol,
                 "correlations_changed": corr > tol,
                 "visible_only_jointly": mx("record_info") > tol or mx("readout_tv") > tol,
                 "information_without_classical_channel": mx("d_observer") > tol}
        nonlocal_ = self.scenario.nonlocal_elements()
        model_channels = [c.describe() for c in getattr(self.model, "channels", ())]
        if not flags["joint_state_changed"]:
            cat = "no_change"
        elif not flags["observer_state_changed"]:
            cat = "joint_only"                       # joint state / correlations change, the observer's do not
        elif self.acting == self.observer:
            cat = "observer_own_action"
        elif nonlocal_:
            cat = "observer_changed_via_flagged_channel"
        elif model_channels:                         # audit 2026-12: a channel postulated by the model itself
            cat = "observer_changed_via_model_channel"
        else:
            cat = "observer_changed_WITHOUT_flagged_channel"
        maxima = {k: mx(k) for k in ("d_full", "d_ab", "d_alice", "d_bob", "d_observer", "observer_tv_max",
                                      "readout_tv", "d_T", "d_chsh", "d_mi", "d_concurrence", "record_info",
                                      "steering", "steering_max", "record_holevo", "consistency")}
        return {"category": cat, "flags": flags, "max": maxima, "nonlocal_elements": nonlocal_,
                "model_channels": model_channels, "experiment_category": self.experiment_category(),
                "helstrom_max": 0.5 * (1 + maxima["d_observer"])}

    def experiment_category(self) -> int:
        """1 / 2 / 3 (``categories``): from the scenario's dynamics and the model's declared channels."""
        from .categories import category_of

        return category_of(list(self.scenario.channels()) + list(getattr(self.model, "channels", ())))

    def holevo_over_actions(self) -> list[float]:
        """chi of the observer's states over all actions (uniform prior), at every time."""
        names = list(self.actions)
        return [holevo([self.snapshots(n)[i].state.ptrace(self.observer) for n in names])
                for i in range(len(self.times))]

    def analyze(self, names: Sequence[str] | None = None) -> dict:
        names = list(names or self.actions)
        out = {"label": self.label, "model": self.model.describe(), "acting": self.acting,
               "observer": self.observer, "reference": self.reference, "times": self.times, "tol": self.tol,
               "nonlocal_elements": self.scenario.nonlocal_elements(), "category": self.experiment_category(),
               "catalog": list(self.catalog), "actions": {}}
        for n in names:
            rows = self.compare(n)
            out["actions"][n] = {"classification": self.classify(rows), "per_time": rows,
                                 "state": [self.describe_state(s) for s in self.snapshots(n)]}
        out["holevo_over_actions"] = self.holevo_over_actions()
        return out


# --------------------------------------------------------------------------- multi-time (process tensors)
def process_tensors(scenario: Scenario, actions: Mapping[str, Protocol], system: str, times: Sequence[float],
                    *, max_step: float = 1e-2) -> dict[str, DensityMatrix]:
    """Choi state of ``system``'s multi-time process for each action of another party."""
    out = {}
    for name, prot in actions.items():
        if system in prot.subsystems:
            raise ValueError("the process tensor is of the OTHER party's system")
        out[name] = DilatedProcess.from_scenario(scenario.with_protocol(prot), system, times, max_step).choi()
    return out


def multi_time_signalling(tensors: Mapping[str, DensityMatrix], reference: str) -> dict[str, float]:
    """Trace distance of each process tensor to the reference one: 0 means no sequence of
    interventions at these times (adaptive ones included) can tell the actions apart."""
    ref = tensors[reference]
    return {k: trace_distance(v, ref) for k, v in tensors.items()}
