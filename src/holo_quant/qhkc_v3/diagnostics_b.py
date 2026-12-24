"""Post hoc diagnostics after the registered stage-B run (not predictions; no pass / fail criteria).

    PYTHONPATH=src python -m holo_quant.qhkc_v3.diagnostics_b

1. Step error of the midpoint rule of qhkc_sim for a smooth pulse, against R2.
2. Truncation of Bob's mode when his qubit is driven (scenario S12/pm_idle), R2 only.
3. Truncation of the pseudomode in the process tensors of the S3 study (experiment E4: n_max = 1 there).
4. Doubled mode decay in S3 / E4: Bob's mode gets 2 lam from the pseudomode AND the study's generic
   ``mode_decay`` (the frozen study code is only read here, never changed).
"""
from __future__ import annotations

import json

import numpy as np

from ..qhkc_ref import scenarios as sc
from ..qhkc_ref.engine_dilation import DilationEngine
from ..qhkc_sim import channels as ch
from ..qhkc_sim.environment import thermal_relaxation
from ..qhkc_sim.process_tensor import DilatedProcess, causal_break, memory
from .engine_sim import SimEngine, to_scenario


def step_error(p) -> None:
    s = next(x for x in sc.s03_alice_local_ops(p) if x["variant"] == "cosine_pulse")
    ref = DilationEngine(s).run()["states"]
    for h in (4e-2, 2e-2, 1e-2, 5e-3, 2.5e-3, 1e-3):
        r = SimEngine(s, h).run()["states"]
        ea, eb = (max(np.max(np.abs(a["reduced"][k] - b["reduced"][k])) for a, b in zip(r, ref)) for k in "AB")
        print(f"step {h:g}: max |d rho_A| {ea:.1e}, max |d rho_B| {eb:.1e}")


def driven_truncation(p) -> None:
    def bob(n):
        s = next(x for x in sc.s12_local_environment({**p, "pseudomode_nmax_B": n}) if x["variant"] == "pm_idle")
        return np.array([x["reduced"]["B"] for x in DilationEngine(s).run()["states"]])

    exact = bob(7)
    for n in range(1, 7):
        print(f"driven qubit, n_max {n}: max |rho_B - rho_B(n_max = 7)| {np.max(np.abs(bob(n) - exact)):.1e}")


def process_truncation(cfg3) -> None:
    pm = cfg3["e4"]["pseudomode"]
    early = [ch.identity(2), ch.unitary(sc.SX), ch.unitary(sc.HADAMARD), ch.replacement(np.diag([0.0, 1.0]), 2)]

    def case(slots, n, noise):
        a = sc.destroy(n)
        h = [sc.term(sc.kron(sc.SP, a) + sc.kron(sc.SM, a.conj().T), ["Q", "M"], np.sqrt(pm["gamma0"] * pm["lam"] / 2))]
        d = [sc.term(a, ["M"], 2 * pm["lam"])]
        if noise:
            d += [sc.term(op, ["Q"], r) for r, op, _ in thermal_relaxation("Q", noise["t1"], noise["t2"])]
        s = sc.make("diagnostic", "e4", [("Q", 2), ("M", n + 1)], np.kron(np.eye(2) / 2, np.diag([1.0] + [0.0] * n)),
                    [slots[0], slots[-1]], hamiltonian=h, dissipators=d, process={"system": "Q", "slots": slots, "probes": []})
        proc = DilatedProcess.from_scenario(to_scenario(s), "Q", slots)
        ups = proc.choi()
        return (ups.matrix, memory(ups, len(slots) - 1), causal_break(proc, early, np.diag([1.0, 0.0]), slot=1),
                np.max(np.abs(ups.matrix - DilationEngine(s).process_tomography())))

    for name, slots, noise in (("Alice's process, K = 3 (as published)", cfg3["e4"]["alice_slots"], None),
                               ("one-party process with Bob's T1/T2, K = 2", cfg3["e4"]["bob_slots"], cfg3["noise"]["B"])):
        r = {n: case(slots, n, noise) for n in (1, 2, 3, 4)}
        for n, (u, mem, cb, gap) in r.items():
            dist = 0.5 * np.abs(np.linalg.eigvalsh(u - r[4][0])).sum()
            print(f"{name}, n_max {n}: memory {mem:.8f} bit, causal break {cb:.8f}, "
                  f"trace distance to n_max 4 {dist:.1e}, |E0 - R2| {gap:.1e}")


def doubled_decay(cfg3) -> None:
    from ..qhkc_sim.environment import pseudomode
    from ..qhkc_sim.studies import s3_alice_bob as s3

    pm = cfg3["e4"]["pseudomode"]
    for label, drop in (("as published", False), ("generic decay of MB removed", True)):
        scen = s3.base_scenario(cfg3, s3.pair_state(cfg3, "phi_plus"), "noisy", modes=("MB",),
                                environments=[pseudomode("B", "MB", pm["gamma0"], pm["lam"])])
        if drop:
            scen.dissipators = [d for d in scen.dissipators if d[2] != "MB"]
        rates = [d.coef for d in scen.lindbladian().dissipators if d.on == ("MB",)]
        ups = DilatedProcess.from_scenario(scen, "B", cfg3["e4"]["bob_slots"], cfg3["max_step"]).choi()
        print(f"S3/E4 Bob's process, {label}: decay rates of MB {rates}, memory {memory(ups, 2):.8f} bit")


if __name__ == "__main__":
    with open("configs/qhkc_sim_v3_stage_b.json", encoding="utf-8") as f:
        params = json.load(f)["scenarios"]
    step_error(params)
    driven_truncation(params)
    with open("configs/qhkc_sim_s3.json", encoding="utf-8") as f:
        s3_config = json.load(f)
    process_truncation(s3_config)
    doubled_decay(s3_config)
