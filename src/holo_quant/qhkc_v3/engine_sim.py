"""E0: translator of the neutral scenario format into the simulator under test (qhkc_sim).

Nothing is computed here: states, dynamics, instruments, partial traces, correlation measures and
process tensors all come from qhkc_sim. ``run`` uses the non-selective executor for the states and the
outcome tree (``history_trajectory``) for the branches, i.e. two separate code paths of qhkc_sim.
"""
from __future__ import annotations

import math

import numpy as np

from ..qhkc_ref import spec as S
from ..qhkc_sim import correlations as corr
from ..qhkc_sim.channels import Channel, Instrument
from ..qhkc_sim.dynamics import mark
from ..qhkc_sim.evolution import Scenario, history_trajectory, run
from ..qhkc_sim.interaction import Protocol, TimedOperation, window
from ..qhkc_sim.process_tensor import DilatedProcess, predict
from ..qhkc_sim.space import Space
from ..qhkc_sim.state import DensityMatrix


def _coef(c: dict):
    """(coefficient, breakpoints) in the form expected by qhkc_sim."""
    if "const" in c:
        return float(c["const"]), ()
    if "window" in c:
        t0, t1, v = c["window"]
        return window(v, t0, t1)
    t0, t1, a = c["cosine"]
    f = lambda t: a * math.sin(math.pi * (t - t0) / (t1 - t0)) ** 2 if t0 <= t < t1 else 0.0    # noqa: E731
    return mark(f, support=(t0, t1)), (t0, t1)


def _operation(ev: dict):
    branches = [[S.dec(k) for k in b] for b in ev["branches"]]
    if len(branches) == 1:
        return Channel(branches[0], ev["label"])
    return Instrument([Channel(b, check=False, trace_preserving=False) for b in branches], name=ev["label"])


def to_scenario(spec: dict) -> Scenario:
    S.validate(spec)
    space = Space([(n, d) for n, d in spec["subsystems"]])
    ham, diss = [], []
    for t in spec.get("hamiltonian", []):
        c, bps = _coef(t["coef"])
        ham.append((c, S.dec(t["op"]), tuple(t["on"]), bps))
    for t in spec.get("dissipators", []):
        c, bps = _coef(t["coef"])
        diss.append((c, S.dec(t["op"]), tuple(t["on"]), bps))
    parties: dict[str, list] = {}
    for ev in spec.get("events", []):
        parties.setdefault(ev["party"], []).append(ev)
    protocols = []
    for party, evs in parties.items():
        subs = tuple(dict.fromkeys(n for ev in evs for n in ev["on"]))
        ops = [TimedOperation(ev["time"], _operation(ev), tuple(ev["on"]), party, ev["label"]) for ev in evs]
        protocols.append(Protocol(party, subs, operations=ops))
    return Scenario(DensityMatrix(S.initial_matrix(spec), space), protocols, ham, diss, label=spec["name"])


class SimEngine:
    name = "E0_qhkc_sim"

    def __init__(self, spec: dict, max_step: float = 1e-2) -> None:
        self.spec, self.max_step = spec, float(max_step)
        self.scenario = to_scenario(spec)

    def run(self) -> dict:
        times = [float(t) for t in self.spec["times"]]
        states = run(self.scenario, times, max_step=self.max_step).states
        trees = history_trajectory(self.scenario, times, max_step=self.max_step)
        return {"engine": self.name, "times": times, "states": [self._observe(r, b) for r, b in zip(states, trees)]}

    def _observe(self, rho: DensityMatrix, branches) -> dict:
        obs = self.spec.get("observe", {})
        metrics = {}
        for a, b in obs.get("pairs", []):
            metrics[f"concurrence:{a},{b}"] = corr.concurrence(rho, a, b)
            metrics[f"chsh:{a},{b}"] = corr.chsh_max(rho, a, b)
            metrics[f"corr:{a},{b}"] = corr.correlation_tensor(rho, a, b)
            for q in (a, b):
                metrics[f"bloch:{q}"] = corr.bloch_vector(rho, q)
        for a, b in obs.get("mi", obs.get("pairs", [])):
            metrics[f"mi:{a},{b}"] = corr.mutual_information(rho, a, b)
        joint = {}
        for j in obs.get("joint", []):
            ea, eb = [S.dec(e) for e in j["effects_a"]], [S.dec(e) for e in j["effects_b"]]
            p = rho.probabilities([np.kron(x, y) for x in ea for y in eb], tuple(j["on_a"] + j["on_b"]))
            joint[j["name"]] = p.reshape(len(ea), len(eb))
        br = {}
        for b in branches:
            key = S.history_key((o[2], o[3]) for o in b.outcomes)
            br[key] = {"p": b.probability, "reduced": {",".join(s): b.state.ptrace(s).matrix
                                                        for s in obs.get("conditional_reduced", [])}}
        return {"rho": rho.matrix, "reduced": {",".join(s): rho.ptrace(s).matrix for s in obs.get("reduced", [])},
                "metrics": metrics, "joint": joint, "branches": br}

    # ------------------------------------------------------------------ process tensor
    def process(self) -> dict:
        """Direct outputs, link-product predictions and the Choi state of the process tensor."""
        proc = self.spec["process"]
        dp = DilatedProcess.from_scenario(self.scenario, proc["system"], [float(t) for t in proc["slots"]], self.max_step)
        ups = dp.choi()
        direct, linked = {}, {}
        for probe in proc["probes"]:
            maps = [Channel([S.dec(k) for k in ks], check=False) for ks in probe["maps"]]
            direct[probe["name"]] = dp.output(maps).matrix
            linked[probe["name"]] = predict(ups, maps)
        return {"direct": direct, "linked": linked, "upsilon": ups.matrix}
