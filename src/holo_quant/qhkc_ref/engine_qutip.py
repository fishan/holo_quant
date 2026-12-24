"""R1: the same neutral scenarios executed with QuTiP 5.

Only QuTiP objects and solvers are used for the physics: ``Qobj`` with tensor dims,
``expand_operator`` (embedding), ``mesolve`` (default Adams integrator; QobjEvo with Python coefficient
functions for smooth drives), ``Qobj.ptrace``, ``expect``, ``concurrence``, ``entropy_mutual``.
The operators themselves come from the spec as explicit matrices (QuTiP's own ``sigmam`` is |1><0|,
the opposite of the spec's convention, so library operators are never substituted).

Integration is split at every timeline point (outputs, events, coefficient breakpoints), so piecewise-
constant coefficients are constant inside each mesolve call.
"""
from __future__ import annotations

import numpy as np
import qutip as qt

from . import spec as S

OPTIONS = {"atol": 1e-12, "rtol": 1e-10, "nsteps": 10 ** 6}
PRUNE = 1e-14


class QutipEngine:
    name = "R1_qutip"

    def __init__(self, spec: dict, options: dict | None = None) -> None:
        self.spec = S.validate(spec)
        self.names, self.dims = S.names(spec), S.dims(spec)
        self.options = dict(OPTIONS, **(options or {}))
        self.idx = lambda on: [self.names.index(n) for n in on]       # noqa: E731
        self.h = [(t["coef"], self._full(S.dec(t["op"]), t["on"])) for t in spec.get("hamiltonian", [])]
        self.c = [(t["coef"], self._full(S.dec(t["op"]), t["on"])) for t in spec.get("dissipators", [])]
        self.events = [dict(ev, _kraus=[[self._full(S.dec(k), ev["on"]) for k in b] for b in ev["branches"]])
                       for ev in spec.get("events", [])]
        self.rho0 = qt.Qobj(S.initial_matrix(spec), dims=[self.dims, self.dims])

    def _full(self, m, on) -> qt.Qobj:
        sub = [self.dims[i] for i in self.idx(on)]
        return qt.expand_operator(qt.Qobj(m, dims=[sub, sub]), dims=self.dims, targets=self.idx(on))

    # ------------------------------------------------------------------ evolution
    def _evolve(self, rho: qt.Qobj, a: float, b: float) -> qt.Qobj:
        mid = 0.5 * (a + b)
        smooth = any(S.coef_smooth(c) and S.coef_active(c, a, b) for c, _ in self.h)
        if smooth:
            static = sum((S.coef_value(c, mid) * op for c, op in self.h if not S.coef_smooth(c)), 0 * self.rho0)
            drives = [[op, (lambda t, cc=c: S.coef_value(cc, t))] for c, op in self.h if S.coef_smooth(c)]
            ham = qt.QobjEvo([static] + drives)
            opts = dict(self.options, max_step=(b - a) / 64)
        else:
            ham = sum((S.coef_value(c, mid) * op for c, op in self.h), 0 * self.rho0)
            opts = self.options
        c_ops = [np.sqrt(S.coef_value(c, mid)) * op for c, op in self.c if S.coef_value(c, mid) > 0]
        res = qt.mesolve(ham, rho, [a, b], c_ops, options=opts)
        return res.states[-1]

    def run(self) -> dict:
        spec = self.spec
        times = [float(t) for t in spec["times"]]
        want = set(times)
        branches = [((), 1.0, self.rho0)]                  # (history, probability, normalised state)
        t_now = times[0]
        snaps = {}
        for t in S.timeline(spec):
            if t > t_now:
                branches = [(k, p, self._evolve(r, t_now, t)) for k, p, r in branches]
                t_now = t
            for ev in (e for e in self.events if float(e["time"]) == t):
                multi = len(ev["_kraus"]) > 1
                new = []
                for key, p, r in branches:
                    for k, ks in enumerate(ev["_kraus"]):
                        sig = sum(kk * r * kk.dag() for kk in ks)
                        tr = float(np.real(sig.tr()))
                        if p * tr > PRUNE:
                            new.append((key + ((ev["label"], k),) if multi else key, p * tr, sig / tr))
                branches = new
            if t in want:
                snaps[t] = self._observe(branches)
        return {"engine": self.name, "times": times, "states": [snaps[t] for t in times]}

    # ------------------------------------------------------------------ observables
    def _observe(self, branches) -> dict:
        obs = self.spec.get("observe", {})
        rho = sum(p * r for _, p, r in branches)
        red = {",".join(s): rho.ptrace(self.idx(s)).full() for s in obs.get("reduced", [])}
        sig = (qt.sigmax(), qt.sigmay(), qt.sigmaz())
        metrics = {}
        for a, b in obs.get("pairs", []):
            rab = rho.ptrace(self.idx([a, b]))
            metrics[f"concurrence:{a},{b}"] = float(qt.concurrence(rab))
            t = np.array([[qt.expect(qt.tensor(x, y), rab) for y in sig] for x in sig]).real
            ev = np.sort(np.linalg.eigvalsh(t.T @ t))[::-1]
            metrics[f"chsh:{a},{b}"] = float(2 * np.sqrt(max(ev[0] + ev[1], 0.0)))
            metrics[f"corr:{a},{b}"] = t
            for q in (a, b):
                rq = rho.ptrace(self.idx([q]))
                metrics[f"bloch:{q}"] = np.array([qt.expect(x, rq) for x in sig]).real
        for a, b in obs.get("mi", obs.get("pairs", [])):
            metrics[f"mi:{a},{b}"] = float(qt.entropy_mutual(rho.ptrace(self.idx([a, b])), 0, 1, base=2))
        joint = {}
        for j in obs.get("joint", []):
            on = j["on_a"] + j["on_b"]
            sub = rho.ptrace(self.idx(on))
            sd = [self.dims[i] for i in self.idx(on)]
            joint[j["name"]] = np.array([[qt.expect(qt.Qobj(np.kron(S.dec(ea), S.dec(eb)), dims=[sd, sd]), sub)
                                          for eb in j["effects_b"]] for ea in j["effects_a"]]).real
        br = {}
        for key, p, r in branches:
            br[S.history_key(key)] = {"p": p, "reduced": {",".join(s): r.ptrace(self.idx(s)).full()
                                                          for s in obs.get("conditional_reduced", [])}}
        return {"rho": rho.full(), "reduced": red, "metrics": metrics, "joint": joint, "branches": br}

    # ------------------------------------------------------------------ process: direct simulation
    def process_outputs(self) -> dict:
        proc = self.spec["process"]
        slots = [float(t) for t in proc["slots"]]
        sys_i = self.names.index(proc["system"])
        out = {}
        for probe in proc["probes"]:
            rho = self.rho0
            for j, kraus in enumerate(probe["maps"]):
                ks = [self._full(S.dec(k), [proc["system"]]) for k in kraus]
                rho = sum(k * rho * k.dag() for k in ks)
                a, b = slots[j], slots[j + 1]
                evs = [e for e in self.events if a <= float(e["time"]) < b]
                pts = sorted({a, b} | {float(e["time"]) for e in evs} | {x for x in S.breakpoints(self.spec) if a < x < b})
                for t0, t1 in zip(pts[:-1], pts[1:]):
                    for e in (e for e in evs if float(e["time"]) == t0):
                        rho = sum(k * rho * k.dag() for br in e["_kraus"] for k in br)
                    rho = self._evolve(rho, t0, t1)
            out[probe["name"]] = rho.ptrace([sys_i]).full()
        return out
