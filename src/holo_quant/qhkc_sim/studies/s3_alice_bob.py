"""Stage S3 of QHKC-sim v2: comparative Alice -> Bob experiments under standard QM (exploratory).

    python -m holo_quant.qhkc_sim.studies.s3_alice_bob --config configs/qhkc_sim_s3.json
        --out reports/QHKC_sim_S3 [--only E1,E2]

E1  catalogue of Alice's local actions (gates, pulses, channels, projective / weak / POVM /
    sequential measurements, continuous monitoring, coupling to her own mode) x initial states
    (phi_plus, partially entangled, Werner) x settings (ideal, separate local noise)
E2  intensity, duration, pulse shape and detuning, channel strength, timing, order
E3  Bob's measurement axis and type; joint correlators; Bob's own sequential effect; B -> A
E4  memory: Alice's process memory; Bob's process tensor for every Alice choice (multi-time
    no-signalling); flagged channels; information backflow in the joint state
E5  controls: product states, mirror (Bob does the action), couplings / shared mode, numerics
E6  Monte Carlo of keyed pair streams decoded by the v1 MF and KH decoders (bridge)

Predictions are in the config (written before data) and checked by ``evaluate``. Nothing here is
a preregistered or confirmatory test. Existing output files are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .. import channels as ch
from ..analysis import AliceBobStudy, bob_catalog, holevo, mirror, multi_time_signalling, process_tensors, \
    product_of_marginals
from ..correlations import chsh_max, concurrence, trace_distance
from ..dynamics import blp
from ..environment import pseudomode, shared_mode, thermal_relaxation
from ..evolution import Scenario
from ..interaction import Protocol, Pulse, exchange, window
from ..measurement import pauli_measurement, sic, trine, weak
from ..models import StandardQM
from ..operators import SIGMA_MINUS, SIGMA_PLUS, X, Z, destroy, pauli_vector
from ..process_tensor import DilatedProcess, causal_break, memory
from ..states import bell, bloch, fock, partially_entangled, product, werner

ROOT = Path(__file__).resolve().parents[4]
H_GATE = (X + Z) / math.sqrt(2)
SELECTIVE = ("measure_z", "measure_x", "measure_xz45", "weak_z_0.3", "trine", "sic", "sequential_zx", "monitor_weak_z")
UNITARY = ("gate_x", "gate_h", "pulse_pi_x_square", "pulse_pi2_y_cosine", "pulse_pi_gauss_detuned")
RESERVED_SEEDS = {20261125, 20261126, 20261127, 20261128, 20261130}


# =========================================================================== builders
def load_config(path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for s in cfg["seeds"]:
        if s in RESERVED_SEEDS or not 5101 <= s <= 5199:
            raise ValueError(f"seed {s} is outside the QHKC exploratory range 5101-5199")
    return cfg


def pair_state(cfg: dict, name: str):
    spec = cfg["states"][name]
    if spec["kind"] == "bell":
        return bell()
    if spec["kind"] == "partially_entangled":
        return partially_entangled(spec["alpha"])
    if spec["kind"] == "werner":
        return werner(spec["visibility"])
    raise ValueError(name)


def generic_product(cfg: dict):
    g = cfg["generic_product"]
    ra, rb = (np.array(g[k], dtype=float) for k in ("bloch_A", "bloch_B"))
    return product(bloch(ra / np.linalg.norm(ra), "A"), bloch(rb / np.linalg.norm(rb), "B"))


def with_modes(state, modes=("MA",)):
    return product(state, *[fock(m, 1, 0) for m in modes]) if modes else state


def local_noise(cfg: dict, setting: str) -> list:
    if setting == "ideal":
        return []
    n = cfg["noise"]
    return thermal_relaxation("A", n["A"]["t1"], n["A"]["t2"]) + thermal_relaxation("B", n["B"]["t1"], n["B"]["t2"])


def mode_decay(cfg: dict, modes) -> list:
    return [(cfg["mode_decay"], destroy(1), m) for m in modes]


def base_scenario(cfg: dict, initial, setting: str, modes=("MA",), couplings=(), environments=(), label="base",
                  extra_dissipators=()) -> Scenario:
    bob_subs = ("B", "MB") if "MB" in modes else ("B",)
    alice_subs = ("A", "MA") if "MA" in modes else ("A",)
    return Scenario(with_modes(initial, modes), protocols=[Protocol("A", alice_subs), Protocol("B", bob_subs)],
                    dissipators=local_noise(cfg, setting) + mode_decay(cfg, modes) + list(extra_dissipators),
                    couplings=list(couplings), environments=list(environments), label=label)


def _area_amp(area: float, duration: float, shape: str) -> float:
    return area / Pulse(1.0, 0.0, duration, "x", shape).area()


def alice_actions(cfg: dict, party: str = "A", q: str = "A", mode: str = "MA") -> dict[str, Protocol]:
    """The E1 catalogue (times from the config window). Every action is local to (q, mode)."""
    t0, t1 = cfg["window"]
    dur = t1 - t0
    subs = (q, mode)
    P = lambda **kw: Protocol(party, subs, **kw)                                  # noqa: E731
    op = lambda t, o, lab: (t, o, q, lab)                                          # noqa: E731
    g_coef, g_bps = window(cfg["local_mode_g"], t0, t1)
    deph_coef, deph_bps = window(1.0, t0, t1)
    coupling = np.kron(SIGMA_PLUS, destroy(1)) + np.kron(SIGMA_MINUS, destroy(1).conj().T)
    s = 1 / math.sqrt(2)
    return {
        "idle": P(),
        "gate_x": P(operations=[op(t0, X, "gate_x")]),
        "gate_h": P(operations=[op(t0, H_GATE, "gate_h")]),
        "pulse_pi_x_square": P(pulses=[(Pulse(_area_amp(math.pi, dur, "square"), t0, dur, "x", "square"), q)]),
        "pulse_pi2_y_cosine": P(pulses=[(Pulse(_area_amp(math.pi / 2, dur, "cosine"), t0, dur, "y", "cosine"), q)]),
        "pulse_pi_gauss_detuned": P(pulses=[(Pulse(_area_amp(math.pi, dur, "gaussian"), t0, dur, "x", "gaussian",
                                                   detuning=2.0), q)]),
        "channel_depolarizing_0.5": P(operations=[op(t0, ch.depolarizing(0.5), "depolarizing")]),
        "channel_amplitude_damping_0.7": P(operations=[op(t0, ch.amplitude_damping(0.7), "amplitude_damping")]),
        "channel_dephasing_0.5": P(operations=[op(t0, ch.dephasing(0.5), "dephasing")]),
        "channel_reset_0": P(operations=[op(t0, ch.replacement(np.diag([1.0, 0.0]), 2, "reset"), "reset")]),
        "measure_z": P(operations=[op(t0, pauli_measurement("z"), "mz")]),
        "measure_x": P(operations=[op(t0, pauli_measurement("x"), "mx")]),
        "measure_xz45": P(operations=[op(t0, pauli_measurement((s, 0.0, s)), "mxz")]),
        "weak_z_0.3": P(operations=[op(t0, weak("z", 0.3), "weak")]),
        "trine": P(operations=[op(t0, trine(), "trine")]),
        "sic": P(operations=[op(t0, sic(), "sic")]),
        "sequential_zx": P(operations=[op(t0, pauli_measurement("z"), "seq_z"),
                                       op(t0 + dur / 2, pauli_measurement("x"), "seq_x")]),
        "monitor_weak_z": P(operations=[op(t0 + i * dur / 10, weak("z", 0.2), f"monitor{i}") for i in range(10)]),
        "continuous_dephasing": P(dissipators=[(deph_coef, Z, q, deph_bps)]),
        "local_mode_coupling": P(hamiltonian=[(g_coef, coupling, (q, mode), g_bps, "local mode coupling")]),
    }


def _study(cfg, scen, actions, times=None, **kw) -> AliceBobStudy:
    return AliceBobStudy(scen, actions, reference=kw.pop("reference", "idle"), times=times or cfg["times"],
                         max_step=kw.pop("max_step", cfg["max_step"]), tol=cfg["tol"], model=StandardQM(), **kw)


def _ab(snap):
    return snap.state.ptrace(("A", "B"))


# =========================================================================== E1
def e1(cfg: dict) -> dict:
    out = {}
    acts = alice_actions(cfg)
    for setting in ("ideal", "noisy"):
        for sname in cfg["states"]:
            scen = base_scenario(cfg, pair_state(cfg, sname), setting, label=f"E1/{sname}/{setting}")
            out[f"{sname}/{setting}"] = _study(cfg, scen, acts, label=f"E1/{sname}/{setting}").analyze()
    return out


# =========================================================================== E2
def e2(cfg: dict) -> dict:
    c = cfg["e2"]
    t0 = cfg["window"][0]
    res: dict = {}
    phi = pair_state(cfg, "phi_plus")
    ideal = base_scenario(cfg, phi, "ideal", modes=())
    # (a) intensity and (b) duration of a square x pulse; analytic d_ab = |sin(theta/2)|
    for key, pulses in (("intensity", [(om, 1.0) for om in c["intensity_omegas"]]),
                        ("duration", [(math.pi, d) for d in c["durations"]])):
        acts = {"idle": Protocol("A", ("A",))}
        for om, d in pulses:
            acts[f"omega={om:.4f},tau={d:g}"] = Protocol("A", ("A",), pulses=[(Pulse(om, t0, d, "x"), "A")]) \
                if om > 0 else Protocol("A", ("A",))
        t_end = t0 + max(d for _, d in pulses) + 0.5
        st = _study(cfg, ideal, acts, times=[0.0, t_end])
        rows = []
        for (om, d), name in zip(pulses, list(acts)[1:]):
            r = st.compare(name)[-1]
            theta = om * d
            rows.append({"omega": om, "tau": d, "theta": theta, "d_ab": r["d_ab"], "analytic": abs(math.sin(theta / 2)),
                         "error": abs(r["d_ab"] - abs(math.sin(theta / 2))), "d_bob": r["d_bob"]})
        res[key] = rows
    # (c) equal area, three shapes x three durations, with and without detuning
    shapes = {}
    for det in (0.0, c["shape_detuning"]):
        acts = {"idle": Protocol("A", ("A",))}
        for shape in ("square", "cosine", "gaussian"):
            for d in c["shape_durations"]:
                acts[f"{shape},tau={d:g}"] = Protocol("A", ("A",), pulses=[
                    (Pulse(_area_amp(c["shape_area"], d, shape), t0, d, "x", shape, detuning=det), "A")])
        t_end = t0 + max(c["shape_durations"]) + 0.5
        st = _study(cfg, ideal, acts, times=[0.0, t_end], max_step=c["max_step_shapes"])
        names = list(acts)[1:]
        finals = {n: _ab(st.snapshots(n)[-1]) for n in names}
        pair = max(trace_distance(finals[a], finals[b]) for a in names for b in names)
        shapes[f"detuning={det:g}"] = {"max_pairwise_d_ab": pair,
                                      "d_ab_vs_idle": {n: st.compare(n)[-1]["d_ab"] for n in names},
                                      "max_d_bob": max(st.compare(n)[-1]["d_bob"] for n in names)}
    res["shapes"] = shapes
    # (d) dephasing strength: CHSH_max and concurrence vs analytic
    acts = {"idle": Protocol("A", ("A",))}
    for p in c["dephasing_p"]:
        acts[f"p={p:g}"] = Protocol("A", ("A",), operations=[(t0, ch.dephasing(p), "A", "dephasing")])
    st = _study(cfg, ideal, acts, times=[0.0, t0 + 0.5])
    rows = []
    for p, name in zip(c["dephasing_p"], list(acts)[1:]):
        ab = _ab(st.snapshots(name)[-1])
        chsh, conc = chsh_max(ab, "A", "B"), concurrence(ab, "A", "B")
        rows.append({"p": p, "chsh_max": chsh, "chsh_analytic": 2 * math.sqrt(1 + (1 - p) ** 2), "concurrence": conc,
                     "concurrence_analytic": 1 - p, "d_bob": st.compare(name)[-1]["d_bob"]})
    res["dephasing"] = rows
    # (e) timing of a z / x measurement under local noise
    noisy = base_scenario(cfg, phi, "noisy", modes=())
    timing = {}
    for axis in ("z", "x"):
        acts = {"idle": Protocol("A", ("A",))}
        for t in c["timing_t"]:
            acts[f"t={t:g}"] = Protocol("A", ("A",), operations=[(t, pauli_measurement(axis), "A", f"m{axis}")])
        st = _study(cfg, noisy, acts, times=[0.0, c["timing_t_final"]])
        finals = [_ab(st.snapshots(n)[-1]) for n in list(acts)[1:]]
        timing[axis] = {"d_ab_vs_idle": [st.compare(n)[-1]["d_ab"] for n in list(acts)[1:]],
                        "range_between_timings": max(trace_distance(a, b) for a in finals for b in finals),
                        "max_d_bob": max(r["d_bob"] for n in list(acts)[1:] for r in st.compare(n))}
    res["timing"] = timing
    # (f) order of two instantaneous operations (ideal)
    pairs = {"H,measure_z": (H_GATE, pauli_measurement("z")),
             "amplitude_damping,X": (ch.amplitude_damping(0.7), X),
             "depolarizing,dephasing": (ch.depolarizing(0.5), ch.dephasing(0.5)),
             "measure_x,measure_z": (pauli_measurement("x"), pauli_measurement("z"))}
    order = {}
    for key, (o1, o2) in pairs.items():
        acts = {"12": Protocol("A", ("A",), operations=[(t0, o1, "A", "first"), (t0 + 0.5, o2, "A", "second")]),
                "21": Protocol("A", ("A",), operations=[(t0, o2, "A", "first"), (t0 + 0.5, o1, "A", "second")])}
        st = _study(cfg, ideal, acts, times=[0.0, t0 + 1.0], reference="12")
        r = st.compare("21")[-1]
        order[key] = {"d_ab_between_orders": r["d_ab"], "d_bob": r["d_bob"],
                      "record_info_12": st.compare("12")[-1]["record_info"],
                      "record_info_21": r["record_info"]}
    res["order"] = order
    return res


# =========================================================================== E3
def extended_catalog(cfg: dict) -> dict:
    c = cfg["e3"]
    cat = dict(bob_catalog())
    for i in range(c["n_theta"]):
        th = math.pi * i / (c["n_theta"] - 1)
        for j in range(c["n_phi"]):
            ph = 2 * math.pi * j / c["n_phi"]
            cat[f"axis(th={th:.3f},ph={ph:.3f})"] = pauli_measurement((math.sin(th) * math.cos(ph),
                                                                       math.sin(th) * math.sin(ph), math.cos(th)))
    for eta in c["weak_etas"]:
        for ax in ("x", "z"):
            cat[f"weak_{ax}_{eta:g}"] = weak(ax, eta)
    return cat


def e3(cfg: dict) -> dict:
    res: dict = {}
    cat = extended_catalog(cfg)
    acts = alice_actions(cfg)
    # (a) every axis / type
    a_rows = {}
    for sname in ("phi_plus", "partial"):
        scen = base_scenario(cfg, pair_state(cfg, sname), "noisy")
        st = _study(cfg, scen, acts, bob_measurements=cat)
        a_rows[sname] = {n: {"max_tv": max(r["observer_tv_max"] for r in st.compare(n)),
                             "argmax_meas": max(((k, v) for r in st.compare(n) for k, v in r["observer_tv"].items()),
                                                key=lambda kv: kv[1])[0],
                             "max_record_info": max(r["record_info"] for r in st.compare(n))} for n in acts}
    res["axes_types"] = {"n_measurements": len(cat), "by_state": a_rows}
    # (b) joint correlator vs a.T.b, phi_plus ideal
    t0 = cfg["window"][0]
    s = 1 / math.sqrt(2)
    alice_axes = {"z": (0, 0, 1), "x": (1, 0, 0), "y": (0, 1, 0), "xz45": (s, 0, s), "111": (1, 1, 1)}
    acts_b = {"idle": Protocol("A", ("A",))}
    for k, ax in alice_axes.items():
        acts_b[f"measure_{k}"] = Protocol("A", ("A",), operations=[(t0, pauli_measurement(ax), "A", f"m{k}")])
    st = _study(cfg, base_scenario(cfg, pair_state(cfg, "phi_plus"), "ideal", modes=()), acts_b, times=[0.0, t0 + 0.5])
    T = np.diag([1.0, -1.0, 1.0])
    bob_axes = [np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
                for th in np.linspace(0, math.pi, cfg["e3"]["n_theta"]) for ph in np.linspace(0, 2 * math.pi, cfg["e3"]["n_phi"], endpoint=False)]
    err, examples = 0.0, []
    for k, ax in alice_axes.items():
        a = np.array(ax, dtype=float) / np.linalg.norm(ax)
        snap = st.snapshots(f"measure_{k}")[-1]
        for b in bob_axes:
            e = sum(p * (1 if rec[0] == 0 else -1) * float(np.real(np.trace(state.ptrace("B").matrix @ pauli_vector(b))))
                    for rec, (p, state) in snap.records.items())
            pred = float(a @ T @ b)
            err = max(err, abs(e - pred))
        b0 = bob_axes[len(bob_axes) // 2]
        examples.append({"alice_axis": k, "bob_axis": b0.round(4).tolist(),
                         "E": sum(p * (1 if rec[0] == 0 else -1) * float(np.real(np.trace(
                             state.ptrace("B").matrix @ pauli_vector(b0)))) for rec, (p, state) in snap.records.items()),
                         "a.T.b": float(a @ T @ b0)})
    res["correlator"] = {"max_error": err, "n_pairs": len(alice_axes) * len(bob_axes), "examples": examples}
    # (c) Bob's own sequential measurement (NSIT), partial state
    scen = base_scenario(cfg, pair_state(cfg, "partial"), "noisy", modes=("MA", "MB"))
    own = {"idle": Protocol("B", ("B", "MB")),
           "bob_measure_x_at_1": Protocol("B", ("B", "MB"), operations=[(1.0, pauli_measurement("x"), "B", "bx")])}
    st = _study(cfg, scen, own, observer="B")
    rows = st.compare("bob_measure_x_at_1")
    res["bob_own_sequential"] = {"max_d_bob": max(r["d_bob"] for r in rows), "max_tv": max(r["observer_tv_max"] for r in rows),
                                 "category": st.classify(rows)["category"]}
    # (d) B -> A: Bob's actions, Alice observes
    bacts = {k: mirror(p, {"A": "B", "MA": "MB"}, "B") for k, p in alice_actions(cfg).items()}
    st = _study(cfg, scen, bacts, observer="A")
    res["b_to_a"] = {n: {"max_d_alice": max(r["d_observer"] for r in st.compare(n)),
                         "max_tv_alice": max(r["observer_tv_max"] for r in st.compare(n)),
                         "max_d_bob_own": max(r["d_bob"] for r in st.compare(n))} for n in bacts}
    return res


# =========================================================================== E4
def e4(cfg: dict) -> dict:
    c = cfg["e4"]
    pm = c["pseudomode"]
    res: dict = {}
    phi = pair_state(cfg, "phi_plus")
    ident = ch.identity(2)
    early = [ident, ch.unitary(X, "X"), ch.unitary(H_GATE, "H"), ch.replacement(np.diag([0.0, 1.0]), 2, "prep1")]
    # (a) Alice's process: private strongly coupled pseudomode vs Markovian local noise
    nm = Scenario(with_modes(phi, ("MA",)), protocols=[Protocol("A", ("A", "MA")), Protocol("B", ("B",))],
                  environments=[pseudomode("A", "MA", pm["gamma0"], pm["lam"])], label="E4a/pseudomode")
    mk = Scenario(phi, protocols=[Protocol("A", ("A",)), Protocol("B", ("B",))],
                  dissipators=thermal_relaxation("A", 1.0 / pm["gamma0"]), label="E4a/markov")
    slots = c["alice_slots"]
    k = len(slots) - 1
    alice_pt = {}
    for key, scen in (("pseudomode", nm), ("markov", mk)):
        proc = DilatedProcess.from_scenario(scen, "A", slots, cfg["max_step"])
        alice_pt[key] = {"memory_bits": memory(proc.choi(), k),
                         "causal_break": causal_break(proc, early, np.diag([1.0, 0.0]), slot=1),
                         "nonlocal_elements": scen.nonlocal_elements()}
    res["alice_process"] = alice_pt
    # (b, c) Bob's process tensor for each Alice choice
    full = alice_actions(cfg)
    choices = {n: full[n] for n in ("idle", "measure_z", "measure_x", "pulse_pi2_y_cosine", "channel_reset_0",
                                     "local_mode_coupling", "monitor_weak_z", "continuous_dephasing")}
    choices["late_measure_x"] = Protocol("A", ("A", "MA"), operations=[(1.5, pauli_measurement("x"), "A", "late_mx")])
    bob_env = pseudomode("B", "MB", pm["gamma0"], pm["lam"])
    variants = {
        "separate": base_scenario(cfg, phi, "noisy", modes=("MA", "MB"), environments=[bob_env]),
        "exchange_xy": base_scenario(cfg, phi, "noisy", modes=("MA", "MB"), environments=[bob_env],
                                     couplings=[exchange(c["exchange_j"], "A", "B", "xy")]),
        "shared_mode": base_scenario(cfg, with_modes(phi, ()), "noisy", modes=("MA", "MB", "MS"),
                                     environments=[bob_env, shared_mode("MS", ("A", "B"), c["shared_mode"]["g"],
                                                                        c["shared_mode"]["kappa"])]),
    }
    bob_pt = {}
    kb = len(c["bob_slots"]) - 1
    for key, scen in variants.items():
        tens = process_tensors(scen, choices, "B", c["bob_slots"], max_step=cfg["max_step"])
        dist = multi_time_signalling(tens, "idle")
        mem = {n: memory(t, kb) for n, t in tens.items()}
        bob_pt[key] = {"distance_to_idle": dist, "max_distance": max(dist.values()), "bob_memory_bits": mem,
                       "memory_spread": max(mem.values()) - min(mem.values()),
                       "nonlocal_elements": scen.nonlocal_elements()}
    res["bob_process"] = bob_pt
    # (d) information backflow in the joint state (Alice's private pseudomode), Bob's state untouched
    scen = Scenario(with_modes(phi, ("MA",)), protocols=[Protocol("A", ("A", "MA")), Protocol("B", ("B",))],
                    environments=[pseudomode("A", "MA", pm["gamma0"], pm["lam"])],
                    dissipators=thermal_relaxation("B", cfg["noise"]["B"]["t1"], cfg["noise"]["B"]["t2"]),
                    label="E4d")
    times = list(np.round(np.arange(0.0, c["blp_t_end"] + 1e-9, c["blp_times_step"]), 10))
    acts = {n: full[n] for n in ("idle", "measure_z", "measure_x", "gate_x", "pulse_pi_x_square", "channel_reset_0")}
    st = _study(cfg, scen, acts, times=times)
    t_after = cfg["window"][1]
    back = {}
    for n in list(acts)[1:]:
        rows = st.compare(n)
        series = [r["d_ab"] for r in rows if r["t"] >= t_after]
        back[n] = {"blp_d_ab": blp(series), "max_d_bob": max(r["d_bob"] for r in rows),
                   "d_ab_series": [round(r["d_ab"], 12) for r in rows]}
    res["joint_backflow"] = {"times": times, "by_action": back}
    # post hoc (config "posthoc", not a prediction): the same with a window longer than the revival period
    t_long = cfg.get("posthoc", {}).get("e4_blp_t_end_long")
    if t_long:
        times_l = list(np.round(np.arange(0.0, t_long + 1e-9, c["blp_times_step"]), 10))
        st = _study(cfg, scen, acts, times=times_l)
        res["posthoc_joint_backflow_long"] = {
            "t_end": t_long, "by_action": {n: {"blp_d_ab": blp([r["d_ab"] for r in st.compare(n) if r["t"] >= t_after]),
                                              "max_d_bob": max(r["d_bob"] for r in st.compare(n))}
                                          for n in list(acts)[1:]}}
    return res


# =========================================================================== E5
def e5(cfg: dict) -> dict:
    c = cfg["e5"]
    res: dict = {}
    acts = alice_actions(cfg)
    # (a) product controls
    prod = {}
    initials = {"marginals_of_partial": product_of_marginals(pair_state(cfg, "partial")),
                "marginals_of_werner": product_of_marginals(pair_state(cfg, "werner")),
                "generic_pure_product": generic_product(cfg)}
    for key, init in initials.items():
        out = _study(cfg, base_scenario(cfg, init, "noisy"), acts, label=f"E5a/{key}").analyze()
        prod[key] = {n: {"max_d_bob": v["classification"]["max"]["d_bob"], "max_d_mi": v["classification"]["max"]["d_mi"],
                         "max_record_info": v["classification"]["max"]["record_info"],
                         "max_d_ab": v["classification"]["max"]["d_ab"]} for n, v in out["actions"].items()}
    res["product"] = prod
    # (b) mirror: Bob performs the actions on a generic pure product state
    bacts = {k: mirror(p, {"A": "B", "MA": "MB"}, "B") for k, p in acts.items()}
    scen = base_scenario(cfg, generic_product(cfg), "ideal", modes=("MA", "MB"))
    out = _study(cfg, scen, bacts, observer="B", label="E5b/mirror").analyze()
    res["mirror"] = {n: {"max_d_bob": v["classification"]["max"]["d_bob"], "category": v["classification"]["category"]}
                     for n, v in out["actions"].items()}
    # (c) couplings and a shared mode
    sub = {n: acts[n] for n in ("idle", "gate_x", "pulse_pi_x_square", "pulse_pi2_y_cosine", "measure_z", "measure_x",
                                "channel_reset_0", "channel_depolarizing_0.5", "local_mode_coupling")}
    coup = {}
    for kind in ("zz", "xy", "heisenberg", "shared_mode"):
        coup[kind] = {}
        for sname, init in (("phi_plus", pair_state(cfg, "phi_plus")), ("generic_product", generic_product(cfg))):
            if kind == "shared_mode":
                scen = base_scenario(cfg, init, "noisy", modes=("MA", "MS"),
                                     environments=[shared_mode("MS", ("A", "B"), c["shared_mode"]["g"],
                                                               c["shared_mode"]["kappa"])])
            else:
                scen = base_scenario(cfg, init, "noisy", couplings=[exchange(c["exchange_j"], "A", "B", kind)])
            out = _study(cfg, scen, sub, label=f"E5c/{kind}/{sname}").analyze()
            coup[kind][sname] = {"nonlocal_elements": out["nonlocal_elements"],
                                 "by_action": {n: {"max_d_bob": v["classification"]["max"]["d_bob"],
                                                   "category": v["classification"]["category"]}
                                               for n, v in out["actions"].items()}}
    res["couplings"] = coup
    # (d) numerics: 4x finer step on E1 phi_plus / noisy
    scen = base_scenario(cfg, pair_state(cfg, "phi_plus"), "noisy")
    coarse = _study(cfg, scen, acts)
    fine = _study(cfg, scen, acts, max_step=c["max_step_fine"])
    diff, bob = 0.0, 0.0
    for n in acts:
        for r0, r1 in zip(coarse.compare(n), fine.compare(n)):
            diff = max(diff, abs(r0["d_ab"] - r1["d_ab"]))
            bob = max(bob, r1["d_bob"])
    res["numerics"] = {"max_step": cfg["max_step"], "max_step_fine": c["max_step_fine"], "max_d_ab_change": diff,
                       "max_d_bob_fine": bob}
    return res


# =========================================================================== E6
def _slot_laws(cfg: dict, scen: Scenario, action: Protocol, t_bob: float):
    from ..bridge import BASES, SlotLaw
    from ..sampling import joint_law

    laws = []
    for b in BASES:
        bob = Protocol("B", scen.protocols[1].subsystems,
                       operations=[(t_bob, pauli_measurement(b.lower()), "B", f"bob_{b}")])
        sc = scen.with_protocol(action).with_protocol(bob)
        branches = StandardQM().branches(sc, [0.0, t_bob], max_step=cfg["max_step"])[-1]
        keys, p = joint_law(branches, ["A", "B"])
        laws.append(SlotLaw([(k[0], k[1][0]) for k in keys], p))
    return laws




def e6(cfg: dict) -> dict:
    from ..bridge import KeyHoloCubeConfig, auc_summary, decode, holm, key_protocol, keyed_series
    from ..sampling import chi2_gof, stream

    c = cfg["e6"]
    acts = alice_actions(cfg)
    protocol = key_protocol(cfg["key_seed"], c["key_length"], c["n_slots"])
    kh_cfg = KeyHoloCubeConfig(dimension=c["kh_dimension"])
    n = c["n_series_per_symbol"]
    out: dict = {"keys": protocol.keys.describe(), "conditions": {}}
    for sname in c["states"]:
        for cname, cond in c["conditions"].items():
            couplings = [exchange(cfg["e5"]["exchange_j"], "A", "B", cond["coupling"])] if "coupling" in cond else []
            scen = base_scenario(cfg, pair_state(cfg, sname), "noisy", couplings=couplings)
            laws = {k: _slot_laws(cfg, scen, acts[cond[k]], c["t_bob"]) for k in ("plus", "minus")}
            exact_tv = max(abs(laws["plus"][b].bob_plus() - laws["minus"][b].bob_plus()) for b in range(3))
            counts = {(k, b): np.zeros(len(laws[k][b].p)) for k in ("plus", "minus") for b in range(3)}
            per_seed, pooled_scores, pooled_y = [], {}, []
            for seed in cfg["seeds"]:
                tag = (sname, cname)
                symbols = stream(seed, "order", *tag).permutation(np.repeat([0, 1], n))
                rb, rs = stream(seed, "bob", *tag), stream(seed, "source", *tag)
                views = []
                for y in symbols:
                    v, audit = keyed_series(laws, protocol.keys, int(y), c["n_slots"], rb, rs,
                                            sampler=c.get("sampler", "joint_v1"))   # S3 run used joint_v1
                    views.append(v)
                    for k in ("plus", "minus"):
                        for b in range(3):
                            m = (audit["action"] == k) & (audit["basis"] == b)
                            counts[(k, b)] += np.bincount(audit["index"][m], minlength=len(laws[k][b].p))
                dec = decode(views, protocol, symbols, kh_cfg)
                per_seed.append({"seed": seed, **{k: v["auc"]["auc"] for k, v in dec.items() if k != "_scores"}})
                for k, v in dec["_scores"].items():
                    pooled_scores.setdefault(k, []).extend(v)
                pooled_y.extend(int(y) for y in symbols)
            pooled = {k: auc_summary(np.array(v), np.array(pooled_y), c["tost_delta"]) for k, v in pooled_scores.items()}
            gof = {f"{k}/{b}": chi2_gof(counts[(k, b)], laws[k][b].p) for k in ("plus", "minus") for b in range(3)}
            out["conditions"][f"{sname}/{cname}"] = {
                "state": sname, "condition": cname, "plus": cond["plus"], "minus": cond["minus"],
                "positive_control": cname.startswith("POSITIVE"), "nonlocal_elements": scen.nonlocal_elements(),
                "exact_bob_tv": exact_tv,
                "exact_bob_p_plus": {k: [laws[k][b].bob_plus() for b in range(3)] for k in ("plus", "minus")},
                "per_seed": per_seed, "pooled": pooled, "mc_gof": gof}
    local = [(key, dec) for key, v in out["conditions"].items() if not v["positive_control"]
             for dec in ("mf_delta", "kh_delta", "marginal_mean")]
    p_holm = holm([out["conditions"][k]["pooled"][d]["p_two_sided"] for k, d in local])
    out["holm_local_auc"] = {f"{k}:{d}": float(p) for (k, d), p in zip(local, p_holm)}
    gof_keys = [(k, g) for k, v in out["conditions"].items() for g in v["mc_gof"]]
    g_holm = holm([out["conditions"][k]["mc_gof"][g]["p"] for k, g in gof_keys])
    out["holm_mc_gof"] = {f"{k}:{g}": float(p) for (k, g), p in zip(gof_keys, g_holm)}
    return out


# =========================================================================== predictions
def _iter_e1(R):
    for key, study in R["E1"].items():
        sname, setting = key.split("/")
        for n, a in study["actions"].items():
            yield sname, setting, n, a


def evaluate(cfg: dict, R: dict) -> list[dict]:
    out = []
    tol = cfg["tol"]

    def add(pid, passed, values):
        spec = next(p for p in cfg["predictions"] if p["id"] == pid)
        out.append({"id": pid, "experiment": spec["experiment"], "statement": spec["statement"],
                    "passed": bool(passed), "values": values})

    if "E1" in R:
        mb = max(a["classification"]["max"]["d_bob"] for *_, a in _iter_e1(R))
        mt = max(a["classification"]["max"]["observer_tv_max"] for *_, a in _iter_e1(R))
        hv = max(max(s["holevo_over_actions"]) for s in R["E1"].values())
        add("P1", mb <= 1e-10 and mt <= 1e-10 and hv <= 1e-10, {"max_d_bob": mb, "max_tv": mt, "max_holevo": hv})
        dmin = min(a["classification"]["max"]["d_full"] for *_, n, a in _iter_e1(R) if n != "idle")
        add("P2", dmin > 1e-3, {"min_over_actions_of_max_d_full": dmin})
        inv = max(max(abs(r.get(k, 0.0)) for r in a["per_time"] for k in ("d_chsh", "d_concurrence", "d_mi"))
                  for s, st, n, a in _iter_e1(R) if st == "ideal" and n in UNITARY)
        dT = min(a["classification"]["max"]["d_T"] for s, st, n, a in _iter_e1(R)
                 if st == "ideal" and n in UNITARY and s in ("phi_plus", "partial"))
        inc = max(max(max(r.get("d_concurrence", 0.0), r["d_mi"]) for r in a["per_time"])
                  for s, st, n, a in _iter_e1(R) if st == "ideal")
        add("P3", inv <= tol and dT > 1e-3 and inc <= tol,
            {"unitary_max_abs_change_chsh_conc_mi": inv, "unitary_min_d_T": dT, "max_increase_conc_or_mi": inc})
        sel = [a["classification"]["max"] for s, st, n, a in _iter_e1(R) if s == "phi_plus" and n in SELECTIVE]
        v = {"min_record_info": min(m["record_info"] for m in sel), "min_steering": min(m["steering"] for m in sel),
             "max_d_bob": max(m["d_bob"] for m in sel), "max_consistency": max(m["consistency"] for m in sel)}
        add("P4", v["min_record_info"] > 1e-3 and v["min_steering"] > 1e-3 and v["max_d_bob"] <= 1e-10
            and v["max_consistency"] <= 1e-10, v)
    if "E2" in R:
        E = R["E2"]
        a_err = max(r["error"] for k in ("intensity", "duration") for r in E[k])
        sh0, sh2 = E["shapes"]["detuning=0"]["max_pairwise_d_ab"], E["shapes"][f"detuning={cfg['e2']['shape_detuning']:g}"]["max_pairwise_d_ab"]
        dep = max(max(abs(r["chsh_max"] - r["chsh_analytic"]), abs(r["concurrence"] - r["concurrence_analytic"]))
                  for r in E["dephasing"])
        o = E["order"]
        order_ok = (o["H,measure_z"]["d_ab_between_orders"] > 1e-3 and o["amplitude_damping,X"]["d_ab_between_orders"] > 1e-3
                    and o["depolarizing,dephasing"]["d_ab_between_orders"] <= tol
                    and o["measure_x,measure_z"]["d_ab_between_orders"] <= tol)
        tz, tx = E["timing"]["z"]["range_between_timings"], E["timing"]["x"]["range_between_timings"]
        bob = max([r["d_bob"] for k in ("intensity", "duration", "dephasing") for r in E[k]]
                  + [E["shapes"][k]["max_d_bob"] for k in E["shapes"]] + [E["timing"][k]["max_d_bob"] for k in E["timing"]]
                  + [v["d_bob"] for v in o.values()])
        add("P5", a_err <= 1e-6 and sh0 <= 1e-4 and sh2 > 1e-3 and dep <= tol and order_ok and tz <= tol and tx > 1e-3
            and bob <= 1e-10,
            {"pulse_analytic_error": a_err, "equal_area_pairwise_no_detuning": sh0, "equal_area_pairwise_detuned": sh2,
             "dephasing_analytic_error": dep, "order": {k: v["d_ab_between_orders"] for k, v in o.items()},
             "timing_range_z": tz, "timing_range_x": tx, "max_d_bob": bob})
    if "E3" in R:
        E = R["E3"]
        tv = max(v["max_tv"] for st in E["axes_types"]["by_state"].values() for v in st.values())
        own = E["bob_own_sequential"]["max_d_bob"]
        ba = max(max(v["max_d_alice"], v["max_tv_alice"]) for v in E["b_to_a"].values())
        add("P6", tv <= 1e-10 and E["correlator"]["max_error"] <= tol and own > 1e-2 and ba <= 1e-10,
            {"max_tv_all_measurements": tv, "n_measurements": E["axes_types"]["n_measurements"],
             "correlator_max_error": E["correlator"]["max_error"], "bob_own_sequential_d": own, "b_to_a_max": ba})
    if "E4" in R:
        E = R["E4"]
        ap = E["alice_process"]
        sep = E["bob_process"]["separate"]
        nl = max(E["bob_process"][k]["max_distance"] for k in ("exchange_xy", "shared_mode"))
        nl_each = min(E["bob_process"][k]["max_distance"] for k in ("exchange_xy", "shared_mode"))
        bl = min(v["blp_d_ab"] for v in E["joint_backflow"]["by_action"].values())
        blb = max(v["max_d_bob"] for v in E["joint_backflow"]["by_action"].values())
        add("P7", ap["pseudomode"]["memory_bits"] > 0.05 and ap["pseudomode"]["causal_break"] > 1e-3
            and ap["markov"]["memory_bits"] <= tol and sep["max_distance"] <= 1e-10
            and min(sep["bob_memory_bits"].values()) > 1e-3 and sep["memory_spread"] <= 1e-10 and nl_each > 1e-3
            and bl > 1e-3 and blb <= 1e-10,
            {"alice_memory_pseudomode": ap["pseudomode"]["memory_bits"], "alice_causal_break": ap["pseudomode"]["causal_break"],
             "alice_memory_markov": ap["markov"]["memory_bits"], "bob_pt_max_distance_separate": sep["max_distance"],
             "bob_memory_min": min(sep["bob_memory_bits"].values()), "bob_memory_spread": sep["memory_spread"],
             "bob_pt_max_distance_flagged": nl, "bob_pt_min_over_flagged_variants": nl_each,
             "min_blp_joint": bl, "max_d_bob_backflow": blb})
    if "E5" in R:
        E = R["E5"]
        pa = max(max(v["max_d_bob"], v["max_d_mi"], v["max_record_info"]) for st in E["product"].values() for v in st.values())
        mi = min(v["max_d_bob"] for n, v in E["mirror"].items() if n != "idle")
        cp = {k: {s: max(v["max_d_bob"] for v in d["by_action"].values()) for s, d in st.items()} for k, st in E["couplings"].items()}
        flagged = all(d["nonlocal_elements"] for st in E["couplings"].values() for d in st.values())
        num = E["numerics"]
        add("P8", pa <= 1e-10 and mi > 1e-3 and all(x > 1e-3 for st in cp.values() for x in st.values()) and flagged
            and num["max_d_ab_change"] <= 1e-4 and num["max_d_bob_fine"] <= 1e-10,
            {"product_max": pa, "mirror_min_d_bob": mi, "coupling_max_d_bob": cp, "all_flagged": flagged,
             "numerics": num})
    if "E6" in R:
        E = R["E6"]
        loc = [v for v in E["conditions"].values() if not v["positive_control"]]
        pos = [v for v in E["conditions"].values() if v["positive_control"]]
        chance = all(v["pooled"][d]["chance_equivalent"] for v in loc for d in ("mf_delta", "kh_delta", "marginal_mean"))
        holm_min = min(E["holm_local_auc"].values())
        pos_auc = min(v["pooled"]["mf_delta"]["auc"] for v in pos)
        mfkh = max(abs(v["pooled"]["mf_delta"]["auc"] - v["pooled"]["kh_delta"]["auc"]) for v in E["conditions"].values())
        gof = min(E["holm_mc_gof"].values())
        add("P9", chance and holm_min > 0.05 and pos_auc > 0.9 and mfkh <= 0.02 and gof > 0.01,
            {"local_all_chance_equivalent": chance, "local_min_holm_p": holm_min, "positive_min_mf_auc": pos_auc,
             "max_abs_mf_minus_kh": mfkh, "mc_gof_min_holm_p": gof,
             "local_auc_range": [min(v["pooled"][d]["auc"] for v in loc for d in ("mf_delta", "kh_delta", "marginal_mean")),
                                 max(v["pooled"][d]["auc"] for v in loc for d in ("mf_delta", "kh_delta", "marginal_mean"))]})
    return out


# =========================================================================== report and CLI
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, complex):
        return [o.real, o.imag]
    return o


def _fmt(x) -> str:
    if isinstance(x, bool):
        return "да" if x else "нет"
    if isinstance(x, float):
        return f"{x:.3g}"
    return str(x)


def report_markdown(cfg: dict, R: dict, preds: list[dict], meta: dict) -> str:
    L = ["# QHKC-sim S3 — эксперименты Alice → Bob (стандартная КМ, исследовательский прогон)", "",
         f"Конфигурация `{meta['config']}` (sha256 `{meta['config_sha256'][:16]}…`), коммит `{meta['git_commit']}`, "
         f"время {meta['elapsed_s']:.0f} с. Отчёт сгенерирован автоматически; разбор — в README.md.", "",
         "## Предсказания (записаны до прогона)", "", "| ID | Эксп. | Итог | Ключевые значения |", "|---|---|---|---|"]
    for p in preds:
        vals = "; ".join(f"{k} = {_fmt(v)}" for k, v in p["values"].items() if not isinstance(v, dict))
        L.append(f"| {p['id']} | {p['experiment']} | {'подтверждено' if p['passed'] else '**не подтверждено**'} | {vals} |")
    if "E1" in R:
        L += ["", "## E1 — каталог действий Алисы", "",
              "Максимумы по времени. d_full — всё состояние, d_ab — пара, d_bob — Боб, TV — его статистика (максимум по каталогу), "
              "readout — совместная статистика (Паули × Паули), rec_info — взаимная информация «запись Алисы : исход Боба».", ""]
        for key, st in R["E1"].items():
            L += [f"### {key}", "", "| действие | категория | d_full | d_ab | d_bob | TV Боба | readout | ΔCHSH | ΔI | rec_info | steering |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for n, a in st["actions"].items():
                m = a["classification"]["max"]
                L.append(f"| {n} | {a['classification']['category']} | {m['d_full']:.3g} | {m['d_ab']:.3g} | {m['d_bob']:.1e} | "
                         f"{m['observer_tv_max']:.1e} | {m['readout_tv']:.3g} | {m['d_chsh']:.3g} | {m['d_mi']:.3g} | "
                         f"{m['record_info']:.3g} | {m['steering']:.3g} |")
            L += ["", f"Holevo χ состояний Боба по всем действиям (макс. по времени): {max(st['holevo_over_actions']):.1e}", ""]
    if "E2" in R:
        E = R["E2"]
        L += ["## E2 — интенсивность, длительность, форма, сила, время, порядок", "",
              "| Ω | τ | θ | d_ab | \\|sin θ/2\\| | d_bob |", "|---|---|---|---|---|---|"]
        for r in E["intensity"] + E["duration"]:
            L.append(f"| {r['omega']:.3f} | {r['tau']:g} | {r['theta']:.3f} | {r['d_ab']:.6f} | {r['analytic']:.6f} | {r['d_bob']:.1e} |")
        L += ["", "Равная площадь π/2, три формы × три длительности: "
              + "; ".join(f"{k}: макс. попарное d_ab = {v['max_pairwise_d_ab']:.2e}" for k, v in E["shapes"].items()), "",
              "| p дефазировки | CHSH_max | аналитика | согласованность | 1 − p |", "|---|---|---|---|---|"]
        for r in E["dephasing"]:
            L.append(f"| {r['p']:g} | {r['chsh_max']:.6f} | {r['chsh_analytic']:.6f} | {r['concurrence']:.6f} | {r['concurrence_analytic']:.6f} |")
        L += ["", "Время измерения (шум T1/T2): " + "; ".join(
            f"ось {k}: разброс конечных ρ_AB = {v['range_between_timings']:.2e}, d_ab к idle = "
            + ", ".join(f"{x:.3f}" for x in v["d_ab_vs_idle"]) for k, v in E["timing"].items()), "",
              "Порядок операций: " + "; ".join(f"{k}: d_ab = {v['d_ab_between_orders']:.3g}, d_bob = {v['d_bob']:.1e}"
                                              for k, v in E["order"].items()), ""]
    if "E3" in R:
        E = R["E3"]
        L += ["## E3 — ось и тип измерения Боба", "",
              f"Измерений в каталоге: {E['axes_types']['n_measurements']}. Максимальная TV по всем действиям: "
              + "; ".join(f"{s}: {max(v['max_tv'] for v in st.values()):.1e}" for s, st in E["axes_types"]["by_state"].items()), "",
              f"Коррелятор a·T·b (Φ⁺): макс. ошибка {E['correlator']['max_error']:.1e} на {E['correlator']['n_pairs']} парах осей.", "",
              f"Собственное предшествующее X-измерение Боба: d_bob = {E['bob_own_sequential']['max_d_bob']:.3f} "
              f"({E['bob_own_sequential']['category']}).", "",
              f"B → A: макс. изменение состояния/статистики Алисы = "
              f"{max(max(v['max_d_alice'], v['max_tv_alice']) for v in E['b_to_a'].values()):.1e}.", ""]
    if "E4" in R:
        E = R["E4"]
        L += ["## E4 — память и время", "",
              "Процесс кубита Алисы: " + "; ".join(f"{k}: память {v['memory_bits']:.3g} бит, причинный разрыв {v['causal_break']:.3g}"
                                                 for k, v in E["alice_process"].items()), "",
              "| вариант | макс. D(Υ_B(выбор), Υ_B(idle)) | память Боба (мин–макс) | нелокальные элементы |", "|---|---|---|---|"]
        for k, v in E["bob_process"].items():
            mem = list(v["bob_memory_bits"].values())
            L.append(f"| {k} | {v['max_distance']:.2e} | {min(mem):.4f}–{max(mem):.4f} | {', '.join(v['nonlocal_elements']) or '—'} |")
        L += ["", "Обратный поток информации в совместном состоянии (приватная псевдомода Алисы): "
              + "; ".join(f"{n}: BLP(d_ab) = {v['blp_d_ab']:.3g}, макс. d_bob = {v['max_d_bob']:.1e}"
                          for n, v in E["joint_backflow"]["by_action"].items()), ""]
        if "posthoc_joint_backflow_long" in E:
            P = E["posthoc_joint_backflow_long"]
            L += [f"Post hoc (не предсказание): то же до t = {P['t_end']:g}: " + "; ".join(
                f"{n}: BLP = {v['blp_d_ab']:.3g}, макс. d_bob = {v['max_d_bob']:.1e}" for n, v in P["by_action"].items()), ""]
    if "E5" in R:
        E = R["E5"]
        L += ["## E5 — контроли", "",
              "Произведение состояний: " + "; ".join(f"{k}: макс(d_bob, ΔI, rec_info) = "
                                                     f"{max(max(v['max_d_bob'], v['max_d_mi'], v['max_record_info']) for v in st.values()):.1e}"
                                                     for k, st in E["product"].items()), "",
              "Зеркало (то же действие делает Боб): мин. d_bob по не-idle действиям = "
              f"{min(v['max_d_bob'] for n, v in E['mirror'].items() if n != 'idle'):.3g}", "",
              "| связь | состояние | макс. d_bob | действие с макс. d_bob | помечено |", "|---|---|---|---|---|"]
        for k, st in E["couplings"].items():
            for s, d in st.items():
                best = max(d["by_action"].items(), key=lambda kv: kv[1]["max_d_bob"])
                L.append(f"| {k} | {s} | {best[1]['max_d_bob']:.3g} | {best[0]} | {'да' if d['nonlocal_elements'] else 'нет'} |")
        L += ["", f"Численный контроль: шаг {E['numerics']['max_step']} → {E['numerics']['max_step_fine']}: "
              f"макс. изменение d_ab = {E['numerics']['max_d_ab_change']:.1e}, d_bob = {E['numerics']['max_d_bob_fine']:.1e}.", ""]
    if "E6" in R:
        E = R["E6"]
        L += ["## E6 — Монте-Карло и декодеры v1 (MF, KH)", "",
              "| состояние / условие | точная TV Боба | AUC MF | AUC KH | AUC маргинала | TOST ±δ (MF) | AUC mf_energy (post hoc) |",
              "|---|---|---|---|---|---|---|"]
        for k, v in E["conditions"].items():
            p = v["pooled"]
            L.append(f"| {k} | {v['exact_bob_tv']:.1e} | {p['mf_delta']['auc']:.4f} | {p['kh_delta']['auc']:.4f} | "
                     f"{p['marginal_mean']['auc']:.4f} | {_fmt(p['mf_delta']['chance_equivalent'])} | "
                     f"{p['mf_energy']['auc']:.4f} |")
        L += ["", f"Мин. Holm-p AUC локальных условий: {min(E['holm_local_auc'].values()):.3g}; "
              f"мин. Holm-p χ² согласия выборки с точным законом: {min(E['holm_mc_gof'].values()):.3g}.", ""]
    return "\n".join(L) + "\n"


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:                                                         # pragma: no cover
        return "unknown"


RUNNERS = {"E1": e1, "E2": e2, "E3": e3, "E4": e4, "E5": e5, "E6": e6}


def run(cfg: dict, only=None, log=print) -> dict:
    R, timing = {}, {}
    for key, fn in RUNNERS.items():
        if only and key not in only:
            continue
        t = time.time()
        R[key] = fn(cfg)
        timing[key] = time.time() - t
        log(f"{key}: {timing[key]:.1f} s")
    R["_timing_s"] = timing
    return R


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/qhkc_sim_s3.json")
    ap.add_argument("--out", default="reports/QHKC_sim_S3")
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    out = Path(args.out)
    targets = [out / "s3_results.json", out / "s3_report.md"]
    if any(t.exists() for t in targets):
        print(f"refusing to overwrite existing results in {out}", file=sys.stderr)
        return 2
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    t0 = time.time()
    R = run(cfg, only)
    preds = evaluate(cfg, R)
    meta = {"config": str(cfg_path).replace("\\", "/"), "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
            "git_commit": _git_commit(), "elapsed_s": time.time() - t0, "python": sys.version.split()[0],
            "numpy": np.__version__, "platform": platform.platform(), "model": StandardQM().describe(),
            "only": only or list(RUNNERS)}
    out.mkdir(parents=True, exist_ok=True)
    targets[0].write_text(json.dumps(_jsonable({"meta": meta, "predictions": preds, "results": R}), ensure_ascii=False,
                                     indent=1), encoding="utf-8", newline="\n")
    targets[1].write_text(report_markdown(cfg, R, preds, meta), encoding="utf-8", newline="\n")
    for p in preds:
        print(f"{p['id']} {p['experiment']}: {'PASS' if p['passed'] else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
