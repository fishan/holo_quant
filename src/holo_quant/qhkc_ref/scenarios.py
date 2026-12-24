"""The 14 stage-B scenario groups (v3 task, section 2) in the neutral format.

Every operator is written out here from first principles (own Pauli matrices, own Kraus operators); the
specs are the common INPUT of all engines. Conventions: |0> = ground state, sigma_minus = |0><1|,
Z = diag(1, -1); bosonic mode truncated at n_max photons, a|n> = sqrt(n)|n-1>.

Each spec carries bookkeeping that no engine reads:
* ``group`` / ``variant`` -- the scenario item of the task and the variant name;
* ``category`` -- 1 (Alice's actions local, entanglement only), 2 (a physical A-B link exists),
  "preparation" (the source entangles A and B before any party acts), "local_bob" (Bob's own actions);
* ``ns`` -- {"reference": variant, "expect": "equal" | "differ"}: compare Bob's reduced state (and Bob's
  outcome law) with that variant, which differs ONLY in Alice's actions (stage-B side check);
* ``analytic`` -- name of an analytic benchmark evaluated by the stage-B runner.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .spec import FORMAT, enc, validate

I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
SM = np.array([[0, 1], [0, 0]], dtype=complex)          # |0><1|  (|1> excited -> |0> ground)
SP = SM.conj().T.copy()                                    # |1><0|


# ---------------------------------------------------------------------- elementary objects
def destroy(n_max: int) -> np.ndarray:
    a = np.zeros((n_max + 1, n_max + 1), dtype=complex)
    for n in range(1, n_max + 1):
        a[n - 1, n] = math.sqrt(n)
    return a


def ket(*amps) -> np.ndarray:
    v = np.asarray(amps, dtype=complex)
    return v / np.linalg.norm(v)


def basis(d: int, i: int) -> np.ndarray:
    v = np.zeros(d, dtype=complex)
    v[i] = 1.0
    return v


def kron(*ops) -> np.ndarray:
    out = np.array([[1.0 + 0j]])
    for o in ops:
        out = np.kron(out, np.asarray(o, dtype=complex))
    return out


def nsig(n) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    n = n / np.linalg.norm(n)
    return n[0] * SX + n[1] * SY + n[2] * SZ


def rot(n, theta: float) -> np.ndarray:
    return math.cos(theta / 2) * I2 - 1j * math.sin(theta / 2) * nsig(n)


def dm(v) -> np.ndarray:
    v = np.asarray(v, dtype=complex).reshape(-1)
    return np.outer(v, v.conj())


def partial(alpha: float) -> np.ndarray:
    """cos a |00> + sin a |11>."""
    return np.array([math.cos(alpha), 0, 0, math.sin(alpha)], dtype=complex)


def psd_sqrt(e: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(0.5 * (e + e.conj().T))
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.conj().T


HADAMARD = (SX + SZ) / math.sqrt(2)
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)


# ---------------------------------------------------------------------- measurements and channels
def projective(n) -> list[list[np.ndarray]]:
    s = nsig(n)
    return [[(I2 + s) / 2], [(I2 - s) / 2]]


AXES = {"Z": (0, 0, 1), "X": (1, 0, 0), "Y": (0, 1, 0)}


def weak(n, eta: float) -> list[list[np.ndarray]]:
    s = nsig(n)
    pp, pm = (I2 + s) / 2, (I2 - s) / 2
    a, b = math.sqrt((1 + eta) / 2), math.sqrt((1 - eta) / 2)
    return [[a * pp + b * pm], [b * pp + a * pm]]


def povm(effects) -> list[list[np.ndarray]]:
    return [[psd_sqrt(np.asarray(e, dtype=complex))] for e in effects]


def trine() -> list[list[np.ndarray]]:
    out = []
    for k in range(3):
        th = 2 * math.pi * k / 3
        out.append((2 / 3) * 0.5 * (I2 + nsig((math.sin(th), 0.0, math.cos(th)))))
    return povm(out)


def sic() -> list[list[np.ndarray]]:
    ns = [(0, 0, 1), (2 * math.sqrt(2) / 3, 0, -1 / 3), (-math.sqrt(2) / 3, math.sqrt(2 / 3), -1 / 3),
          (-math.sqrt(2) / 3, -math.sqrt(2 / 3), -1 / 3)]
    return povm([0.25 * (I2 + nsig(n)) for n in ns])


def lossy_qubit_detector(n, eta: float, dark: float) -> list[list[np.ndarray]]:
    """Outcomes +, -, none. Works with probability eta (projective); otherwise a dark count (prob dark,
    random sign) or no click; a failed detection leaves the qubit untouched."""
    s = nsig(n)
    pp, pm = (I2 + s) / 2, (I2 - s) / 2
    f = (1 - eta)
    return [[math.sqrt(eta) * pp, math.sqrt(f * dark / 2) * I2],
            [math.sqrt(eta) * pm, math.sqrt(f * dark / 2) * I2],
            [math.sqrt(f * (1 - dark)) * I2]]


def photon_detector(eta: float, dark: float) -> list[list[np.ndarray]]:
    """Qutrit {|H>=0, |V>=1, |vac>=2}: outcomes H, V, none. An undetected photon is absorbed (-> vac);
    dark counts click H or V from the vacuum."""
    p = [dm(basis(3, i)) for i in range(3)]
    absorb = [math.sqrt(1 - eta) * np.outer(basis(3, 2), basis(3, i)) for i in (0, 1)]
    return [[math.sqrt(eta) * p[0], math.sqrt(dark / 2) * p[2]],
            [math.sqrt(eta) * p[1], math.sqrt(dark / 2) * p[2]],
            absorb + [math.sqrt(1 - dark) * p[2]]]


def depolarizing(p: float) -> list[list[np.ndarray]]:
    return [[math.sqrt(1 - 0.75 * p) * I2, math.sqrt(p / 4) * SX, math.sqrt(p / 4) * SY, math.sqrt(p / 4) * SZ]]


def amplitude_damping(g: float) -> list[list[np.ndarray]]:
    return [[np.array([[1, 0], [0, math.sqrt(1 - g)]], dtype=complex), math.sqrt(g) * SM]]


def phase_damping(lam: float) -> list[list[np.ndarray]]:
    """Nielsen & Chuang (2010) eq. 8.127-8.128: E0 = diag(1, sqrt(1-lam)), E1 = diag(0, sqrt(lam))."""
    return [[np.diag([1, math.sqrt(1 - lam)]).astype(complex), np.diag([0, math.sqrt(lam)]).astype(complex)]]


def unitary(u) -> list[list[np.ndarray]]:
    return [[np.asarray(u, dtype=complex)]]


# ---------------------------------------------------------------------- spec helpers
def const(v):
    return {"const": float(v)}


def window(t0, t1, v):
    return {"window": [float(t0), float(t1), float(v)]}


def cosine(t0, t1, a):
    return {"cosine": [float(t0), float(t1), float(a)]}


def term(op, on, coef) -> dict:
    return {"op": enc(op), "on": list(on), "coef": coef if isinstance(coef, dict) else const(coef)}


def event(time, party, on, label, branches) -> dict:
    return {"time": float(time), "party": party, "on": list(on), "label": label,
            "branches": [[enc(k) for k in b] for b in branches]}


def joint(name, on_a, ea, on_b, eb) -> dict:
    return {"name": name, "on_a": list(on_a), "effects_a": [enc(e) for e in ea], "on_b": list(on_b),
            "effects_b": [enc(e) for e in eb]}


def qubit_effects(axis) -> list[np.ndarray]:
    s = nsig(AXES[axis] if isinstance(axis, str) else axis)
    return [(I2 + s) / 2, (I2 - s) / 2]


def std_joints(a="A", b="B", axes=("Z", "X")) -> list[dict]:
    return [joint(f"{x}{y}", [a], qubit_effects(x), [b], qubit_effects(y)) for x in axes for y in axes]


def make(group, variant, subsystems, initial, times, *, hamiltonian=(), dissipators=(), events=(),
         observe=None, process=None, category=1, ns=None, analytic=None, notes="") -> dict:
    ini = np.asarray(initial, dtype=complex)
    spec = {"format": FORMAT, "group": group, "variant": variant, "name": f"{group}/{variant}",
            "subsystems": [[n, int(d)] for n, d in subsystems],
            "initial": {"kind": "ket", "data": enc(ini)} if ini.ndim == 1 else {"kind": "dm", "data": enc(ini)},
            "times": [float(t) for t in times], "hamiltonian": list(hamiltonian),
            "dissipators": list(dissipators), "events": list(events), "observe": observe or {},
            "category": category, "notes": notes}
    if process:
        spec["process"] = process
    if ns:
        spec["ns"] = ns
    if analytic:
        spec["analytic"] = analytic
    return validate(spec)


def _lin(t1, n):
    return list(np.round(np.linspace(0.0, t1, n), 12))


def _fields(p, a="A", b="B") -> list[dict]:
    ha, hb = p["field_A"], p["field_B"]
    return [term(SX, [a], ha[0]), term(SZ, [a], ha[1]), term(SZ, [b], hb[0]), term(SX, [b], hb[1])]


def _mixed_partial(p) -> np.ndarray:
    v = float(p["werner_v"])
    return v * dm(partial(p["alpha"])) + (1 - v) * np.eye(4) / 4


OBS_AB = {"reduced": [["A"], ["B"], ["A", "B"]], "pairs": [["A", "B"]], "conditional_reduced": [["B"]]}


# ---------------------------------------------------------------------- the 14 groups
def s01_preparation(p) -> list[dict]:
    g, times = "S01_preparation", _lin(1.5, 16)
    zz = term(kron(SZ, SZ), ["A", "B"], window(0, 1, math.pi / 4))
    prep = event(0.0, "source", ["A", "B"], "prep_ry", unitary(kron(rot((0, 1, 0), math.pi / 2),
                                                                      rot((0, 1, 0), math.pi / 2))))
    obs = {**OBS_AB, "joint": std_joints()}
    sub = [("A", 2), ("B", 2)]
    v0 = kron(basis(2, 0), basis(2, 0)).reshape(-1)
    noise = [term(SZ, ["A"], 0.1), term(SZ, ["B"], 0.1), term(SM, ["B"], 0.1)]
    return [
        make(g, "ising_ideal", sub, v0, times, hamiltonian=[zz], events=[prep], observe=obs,
             category="preparation", analytic="prep_concurrence"),
        make(g, "ising_fields", sub, v0, times, hamiltonian=[zz] + _fields(p), events=[prep], observe=obs,
             category="preparation"),
        make(g, "ising_noisy", sub, v0, times, hamiltonian=[zz], dissipators=noise, events=[prep], observe=obs,
             category="preparation"),
        make(g, "gates_then_fields", sub, v0, _lin(1.0, 11), hamiltonian=_fields(p),
             events=[event(0.0, "source", ["A"], "had", unitary(HADAMARD)),
                     event(0.0, "source", ["A", "B"], "cnot", unitary(CNOT))], observe=obs, category="preparation"),
    ]


def s02_alice_measurement(p) -> list[dict]:
    g, times, t = "S02_alice_measurement", _lin(1.0, 11), 0.45
    obl = p["oblique_axis"]
    out = []
    for name, br in (("idle", None), ("Z", projective(AXES["Z"])), ("X", projective(AXES["X"])),
                     ("Y", projective(AXES["Y"])), ("oblique", projective(obl))):
        evs = [] if br is None else [event(t, "A", ["A"], f"A_meas_{name}", br)]
        out.append(make(g, name, [("A", 2), ("B", 2)], _mixed_partial(p), times, hamiltonian=_fields(p), events=evs,
                        observe={**OBS_AB, "joint": std_joints()},
                        ns=None if br is None else {"reference": "idle", "expect": "equal"}))
    return out


def s03_alice_local_ops(p) -> list[dict]:
    g, times = "S03_alice_local_ops", _lin(1.0, 11)
    sq = [term(SX, ["A"], window(0.2, 0.6, 0.5 * 4.0)), term(SZ, ["A"], window(0.2, 0.6, 0.5 * 1.5))]
    variants = {
        "idle": ([], []),
        "unitary": ([], [event(0.3, "A", ["A"], "A_rx", unitary(rot((1, 0, 0), math.pi / 3)))]),
        "square_pulse_detuned": (sq, []),
        "cosine_pulse": ([term(SY, ["A"], cosine(0.2, 0.7, 3.0))], []),
        "channel_ad": ([], [event(0.4, "A", ["A"], "A_ad", amplitude_damping(0.4))]),
        "sequence": ([term(SX, ["A"], window(0.5, 0.8, 1.5))],
                     [event(0.15, "A", ["A"], "A_rx2", unitary(rot((1, 0, 0), math.pi / 2))),
                      event(0.35, "A", ["A"], "A_dep", depolarizing(0.3)),
                      event(0.85, "A", ["A"], "A_pd", phase_damping(0.5))]),
    }
    return [make(g, name, [("A", 2), ("B", 2)], _mixed_partial(p), times, hamiltonian=_fields(p) + h, events=evs,
                 observe={**OBS_AB, "joint": std_joints()},
                 ns=None if name == "idle" else {"reference": "idle", "expect": "equal"})
            for name, (h, evs) in variants.items()]


def s04_bob_measurement(p) -> list[dict]:
    g, times = "S04_bob_measurement", _lin(1.0, 11)
    obs = {**OBS_AB, "conditional_reduced": [["A"], ["B"]], "joint": std_joints()}
    insts = {"Z": projective(AXES["Z"]), "X": projective(AXES["X"]), "Y": projective(AXES["Y"]),
             "oblique": projective(p["oblique_axis"]), "trine": trine(), "sic": sic(),
             "weak": weak(AXES["Z"], 0.5)}
    out = []
    for name, br in insts.items():
        evs = [event(0.5, "B", ["B"], f"B_{name}", br), event(0.75, "A", ["A"], "A_Z", projective(AXES["Z"]))]
        out.append(make(g, name, [("A", 2), ("B", 2)], _mixed_partial(p), times, hamiltonian=_fields(p), events=evs,
                        observe=obs, category="local_bob"))
    evs = [event(0.25, "A", ["A"], "A_X", projective(AXES["X"])), event(0.5, "B", ["B"], "B_Z", projective(AXES["Z"]))]
    out.append(make(g, "alice_first", [("A", 2), ("B", 2)], _mixed_partial(p), times, hamiltonian=_fields(p),
                    events=evs, observe=obs, category="local_bob"))
    return out


def s05_sequential(p) -> list[dict]:
    g, times = "S05_sequential", _lin(1.2, 13)
    alice = [event(0.2, "A", ["A"], "A1_Z", projective(AXES["Z"])), event(0.6, "A", ["A"], "A2_X", projective(AXES["X"]))]
    bob = [event(0.4, "B", ["B"], "B1_X", projective(AXES["X"])), event(0.8, "B", ["B"], "B2_weakZ", weak(AXES["Z"], 0.6)),
           event(1.0, "B", ["B"], "B3_Z", projective(AXES["Z"]))]
    noise = [term(SM, ["B"], 0.3), term(SZ, ["A"], 0.1)]
    obs = {**OBS_AB, "conditional_reduced": [["A"], ["B"]]}
    out = []
    for noisy in (False, True):
        suf = "_T1" if noisy else ""
        diss = noise if noisy else []
        out.append(make(g, "alice_idle" + suf, [("A", 2), ("B", 2)], _mixed_partial(p), times, hamiltonian=_fields(p),
                        dissipators=diss, events=sorted(bob, key=lambda e: e["time"]), observe=obs))
        out.append(make(g, "full" + suf, [("A", 2), ("B", 2)], _mixed_partial(p), times, hamiltonian=_fields(p),
                        dissipators=diss, events=sorted(alice + bob, key=lambda e: e["time"]), observe=obs,
                        ns={"reference": "alice_idle" + suf, "expect": "equal"}))
    return out


def s06_partial_measurement(p) -> list[dict]:
    g, times = "S06_partial_measurement", _lin(1.0, 11)
    sub = [("A1", 2), ("A2", 2), ("B", 2)]
    ghz = (kron(basis(2, 0), basis(2, 0), basis(2, 0)) + kron(basis(2, 1), basis(2, 1), basis(2, 1))).reshape(-1)
    w = (kron(basis(2, 1), basis(2, 0), basis(2, 0)) + kron(basis(2, 0), basis(2, 1), basis(2, 0))
         + kron(basis(2, 0), basis(2, 0), basis(2, 1))).reshape(-1)
    states = {"ghz": ghz / np.linalg.norm(ghz), "w": w / np.linalg.norm(w)}
    h = [term(SX, ["A1"], 0.5), term(SZ, ["A2"], 0.3), term(SZ, ["B"], 0.8), term(SX, ["B"], 0.3),
         term(kron(SX, SX), ["A1", "A2"], 0.7)]                       # coupling INSIDE Alice's register
    obs = {"reduced": [["B"], ["A1", "A2"], ["A1", "B"], ["A2", "B"]], "pairs": [["A1", "B"], ["A2", "B"]],
           "conditional_reduced": [["B"], ["A2", "B"]]}
    out = []
    for sname, psi in states.items():
        out.append(make(g, f"{sname}_idle", sub, psi, times, hamiltonian=h, observe=obs))
        for basis_name in ("Z", "X"):
            evs = [event(0.3, "A", ["A1"], f"A1_{basis_name}", projective(AXES[basis_name])),
                   event(0.6, "A", ["A2"], "A2_weakX", weak(AXES["X"], 0.4))]
            out.append(make(g, f"{sname}_A1{basis_name}", sub, psi, times, hamiltonian=h, events=evs, observe=obs,
                            ns={"reference": f"{sname}_idle", "expect": "equal"}))
    return out


def s07_lossy_measurement(p) -> list[dict]:
    g, times = "S07_lossy_measurement", _lin(1.0, 11)
    sub = [("A", 2), ("B", 3)]
    a = p["alpha"]
    psi = (math.cos(a) * kron(basis(2, 0), basis(3, 0)) + math.sin(a) * kron(basis(2, 1), basis(3, 1))).reshape(-1)
    rot_b = np.zeros((3, 3), dtype=complex)
    rot_b[0, 1] = rot_b[1, 0] = 1.0
    h = [term(SX, ["A"], 0.5), term(SZ, ["A"], 0.2), term(rot_b, ["B"], 0.6)]
    loss = [term(np.outer(basis(3, 2), basis(3, 0)), ["B"], 0.4), term(np.outer(basis(3, 2), basis(3, 1)), ["B"], 0.4)]
    det_b = photon_detector(0.7, 0.02)
    eb = [sum(k.conj().T @ k for k in br) for br in det_b]
    obs = {"reduced": [["A"], ["B"], ["A", "B"]], "mi": [["A", "B"]], "conditional_reduced": [["B"]],
           "joint": [joint("AZ_Bdet", ["A"], qubit_effects("Z"), ["B"], eb),
                     joint("AX_Bdet", ["A"], qubit_effects("X"), ["B"], eb)]}
    bob = event(0.8, "B", ["B"], "B_det", det_b)
    variants = {
        "idle": [],
        "bob_only": [bob],
        "alice_lossy": [event(0.5, "A", ["A"], "A_det", lossy_qubit_detector(AXES["X"], 0.8, 0.05)), bob],
        "alice_ideal": [event(0.5, "A", ["A"], "A_det", projective(AXES["X"])), bob],
    }
    return [make(g, name, sub, psi, times, hamiltonian=h, dissipators=loss, events=evs, observe=obs,
                 ns=({"reference": "bob_only", "expect": "equal"} if name.startswith("alice") else None))
            for name, evs in variants.items()]


def s08_depolarization(p) -> list[dict]:
    g, times = "S08_depolarization", _lin(2.0, 21)
    psi = partial(p["alpha"])
    gb, ga = 0.6, 0.3
    dep_b = [term(s, ["B"], gb / 4) for s in (SX, SY, SZ)]
    dep_a = [term(s, ["A"], ga / 4) for s in (SX, SY, SZ)]
    obs = {**OBS_AB, "joint": std_joints()}
    sub = [("A", 2), ("B", 2)]
    return [
        make(g, "B_markov", sub, psi, times, dissipators=dep_b, observe=obs, analytic="depolarizing_bloch"),
        make(g, "AB_markov", sub, psi, times, dissipators=dep_b + dep_a, observe=obs,
             ns={"reference": "B_markov", "expect": "equal"}),
        make(g, "A_channel", sub, psi, times, dissipators=dep_b, observe=obs,
             events=[event(0.5, "A", ["A"], "A_dep", depolarizing(0.5))], ns={"reference": "B_markov", "expect": "equal"}),
        make(g, "B_markov_fields", sub, psi, times, hamiltonian=_fields(p), dissipators=dep_b, observe=obs),
        make(g, "AB_markov_fields", sub, psi, times, hamiltonian=_fields(p), dissipators=dep_b + dep_a, observe=obs,
             ns={"reference": "B_markov_fields", "expect": "equal"}),
    ]


def _coherent_partial(p) -> np.ndarray:
    return kron(rot((0, 1, 0), 0.5), rot((0, 1, 0), 0.7)) @ partial(p["alpha"])


def s09_decoherence(p) -> list[dict]:
    g, times = "S09_decoherence", _lin(2.0, 21)
    psi = _coherent_partial(p)
    sub = [("A", 2), ("B", 2)]
    deph = [term(SZ, ["A"], 0.4 / 2), term(SZ, ["B"], 0.25 / 2)]
    t1, nth = 2.0, 0.3
    thermal = [term(SM, ["B"], (nth + 1) / t1), term(SP, ["B"], nth / t1), term(SZ, ["B"], 0.1)]
    monitor = [term(SZ, ["A"], window(0.5, 1.2, 2.0))]
    obs = {**OBS_AB, "joint": std_joints()}
    return [
        make(g, "dephasing", sub, psi, times, dissipators=deph, observe=obs, analytic="dephasing_coherence"),
        make(g, "thermal_B", sub, psi, times, dissipators=thermal, observe=obs),
        make(g, "thermal_B_alice_monitor", sub, psi, times, dissipators=thermal + monitor, observe=obs,
             ns={"reference": "thermal_B", "expect": "equal"}),
        make(g, "thermal_B_fields", sub, psi, times, hamiltonian=_fields(p), dissipators=thermal, observe=obs),
        make(g, "thermal_B_fields_alice_monitor", sub, psi, times, hamiltonian=_fields(p),
             dissipators=thermal + monitor, observe=obs, ns={"reference": "thermal_B_fields", "expect": "equal"}),
    ]


def s10_amplitude_damping(p) -> list[dict]:
    g, times = "S10_amplitude_damping", _lin(3.0, 31)
    psi = partial(p["alpha_esd"])
    sub = [("A", 2), ("B", 2)]
    ad = [term(SM, ["A"], 0.5), term(SM, ["B"], 0.5)]
    obs = {**OBS_AB, "joint": std_joints()}
    return [
        make(g, "both", sub, psi, times, dissipators=ad, observe=obs, analytic="ad_concurrence_esd"),
        make(g, "both_alice_extra", sub, psi, times, dissipators=ad, observe=obs,
             events=[event(1.0, "A", ["A"], "A_ad", amplitude_damping(0.5))], ns={"reference": "both", "expect": "equal"}),
        make(g, "A_only", sub, psi, times, dissipators=ad[:1], observe=obs),
        make(g, "both_fields", sub, psi, times, hamiltonian=_fields(p), dissipators=ad, observe=obs),
    ]


def s11_phase_damping(p) -> list[dict]:
    g, times = "S11_phase_damping", _lin(1.2, 13)
    psi = _coherent_partial(p)
    sub = [("A", 2), ("B", 2)]
    lam = 0.3
    ev_a = [event(t, "A", ["A"], f"A_pd{i}", phase_damping(lam)) for i, t in enumerate((0.3, 0.6, 0.9))]
    ev_b = [event(t, "B", ["B"], f"B_pd{i}", phase_damping(lam)) for i, t in enumerate((0.45, 0.75))]
    obs = {**OBS_AB, "joint": std_joints()}
    srt = lambda evs: sorted(evs, key=lambda e: e["time"])          # noqa: E731
    return [
        make(g, "events_noH", sub, psi, times, events=srt(ev_a + ev_b), observe=obs, analytic="phase_damping_events"),
        make(g, "bob_events_noH", sub, psi, times, events=srt(ev_b), observe=obs),
        make(g, "events", sub, psi, times, hamiltonian=_fields(p), events=srt(ev_a + ev_b), observe=obs,
             ns={"reference": "bob_events", "expect": "equal"}),
        make(g, "bob_events", sub, psi, times, hamiltonian=_fields(p), events=srt(ev_b), observe=obs),
        make(g, "continuous", sub, psi, times, hamiltonian=_fields(p),
             dissipators=[term(SZ, ["A"], 0.2), term(SZ, ["B"], 0.15)], observe=obs),
    ]


def _pseudomode(q, m, gamma0, lam, n_max) -> tuple[list[dict], list[dict]]:
    a = destroy(n_max)
    omega = math.sqrt(gamma0 * lam / 2)
    h = [term(kron(SP, a) + kron(SM, a.conj().T), [q, m], omega)]
    return h, [term(a, [m], 2 * lam)]


def s12_local_environment(p) -> list[dict]:
    g, times = "S12_local_environment", _lin(3.0, 31)
    nb = int(p["pseudomode_nmax_B"])
    sub = [("A", 2), ("B", 2), ("MA", 2), ("MB", nb + 1)]
    psi = kron(partial(p["alpha"]), basis(2, 0), basis(nb + 1, 0)).reshape(-1)
    ha, da = _pseudomode("A", "MA", 2.0, 1.0, 1)
    hb, db = _pseudomode("B", "MB", 5.0, 1.0, nb)
    h = ha + hb + [term(SX, ["B"], 0.4)]
    obs = {"reduced": [["A"], ["B"], ["A", "B"], ["B", "MB"]], "pairs": [["A", "B"]], "conditional_reduced": [["B"]],
           "joint": std_joints()}
    out = [make(g, "pm_idle", sub, psi, times, hamiltonian=h, dissipators=da + db, observe=obs)]
    variants = {
        "pm_alice_pulse": ([term(SX, ["A"], window(0.3, 0.4, 0.5 * math.pi / 0.1))], []),
        "pm_alice_measure": ([], [event(0.5, "A", ["A"], "A_Z", projective(AXES["Z"]))]),
        "pm_alice_measure_X_and_kick": ([], [event(0.5, "A", ["A"], "A_X", projective(AXES["X"])),
                                             event(1.2, "A", ["A"], "A_kick", unitary(rot((0, 1, 0), 1.3)))]),
    }
    for name, (hx, evs) in variants.items():
        out.append(make(g, name, sub, psi, times, hamiltonian=h + hx, dissipators=da + db, events=evs, observe=obs,
                        ns={"reference": "pm_idle", "expect": "equal"}))
    # single excitation on Bob's qubit, no drive: analytic damped Jaynes-Cummings amplitude
    sub1 = [("B", 2), ("MB", nb + 1)]
    out.append(make(g, "pm_single_excitation", sub1, kron(basis(2, 1), basis(nb + 1, 0)).reshape(-1), times,
                    hamiltonian=_pseudomode("B", "MB", 5.0, 1.0, nb)[0], dissipators=db,
                    observe={"reduced": [["B"], ["MB"]]}, category="local_bob", analytic="pseudomode_G"))
    # finite spin bath of Bob (flip-flop couplings) -- recurrences
    subs = [("A", 2), ("B", 2), ("E1", 2), ("E2", 2)]
    psis = kron(partial(p["alpha"]), basis(2, 0), basis(2, 1)).reshape(-1)
    ff = 0.5 * (kron(SX, SX) + kron(SY, SY))
    hs = [term(ff, ["B", "E1"], 1.0), term(ff, ["B", "E2"], 0.6), term(SZ, ["E1"], 0.3), term(SX, ["A"], 0.5)]
    obs_s = {"reduced": [["A"], ["B"], ["A", "B"]], "pairs": [["A", "B"]], "conditional_reduced": [["B"]]}
    out.append(make(g, "spin_bath_idle", subs, psis, times, hamiltonian=hs, observe=obs_s))
    out.append(make(g, "spin_bath_alice_measure", subs, psis, times, hamiltonian=hs, observe=obs_s,
                    events=[event(0.7, "A", ["A"], "A_X", projective(AXES["X"]))],
                    ns={"reference": "spin_bath_idle", "expect": "equal"}))
    return out


def s13_shared_mode(p) -> list[dict]:
    """Category 2: a physical link A-M-B exists; Alice's action is EXPECTED to reach Bob (positive control)."""
    g, times = "S13_shared_mode", _lin(3.0, 31)
    n = int(p["shared_nmax"])
    a = destroy(n)
    sub = [("A", 2), ("B", 2), ("M", n + 1)]
    psi = kron(partial(p["alpha"]), basis(n + 1, 0)).reshape(-1)
    h = [term(kron(SP, a) + kron(SM, a.conj().T), ["A", "M"], 1.0),
         term(kron(SP, a) + kron(SM, a.conj().T), ["B", "M"], 1.0)]
    diss = [term(a, ["M"], 0.5)]
    obs = {"reduced": [["A"], ["B"], ["A", "B"], ["M"]], "pairs": [["A", "B"]], "conditional_reduced": [["B"]],
           "joint": std_joints()}
    out = [make(g, "idle", sub, psi, times, hamiltonian=h, dissipators=diss, observe=obs, category=2)]
    for name, evs in (("alice_pi", [event(0.3, "A", ["A"], "A_pi", unitary(SX))]),
                      ("alice_measure", [event(0.3, "A", ["A"], "A_Z", projective(AXES["Z"]))])):
        out.append(make(g, name, sub, psi, times, hamiltonian=h, dissipators=diss, events=evs, observe=obs, category=2,
                        ns={"reference": "idle", "expect": "differ"}))
    # chain A - M1 - M2 - B (intermediate medium)
    a1 = destroy(1)
    subc = [("A", 2), ("B", 2), ("M1", 2), ("M2", 2)]
    psic = kron(partial(p["alpha"]), basis(2, 0), basis(2, 0)).reshape(-1)
    hc = [term(kron(SP, a1) + kron(SM, a1.conj().T), ["A", "M1"], 1.0),
          term(kron(a1.conj().T, a1) + kron(a1, a1.conj().T), ["M1", "M2"], 1.0),
          term(kron(SP, a1) + kron(SM, a1.conj().T), ["B", "M2"], 1.0)]
    dc = [term(a1, ["M1"], 0.2), term(a1, ["M2"], 0.2)]
    obs_c = {"reduced": [["A"], ["B"], ["A", "B"]], "pairs": [["A", "B"]], "conditional_reduced": [["B"]]}
    out.append(make(g, "chain_idle", subc, psic, times, hamiltonian=hc, dissipators=dc, observe=obs_c, category=2))
    out.append(make(g, "chain_alice_pi", subc, psic, times, hamiltonian=hc, dissipators=dc, observe=obs_c, category=2,
                    events=[event(0.3, "A", ["A"], "A_pi", unitary(SX))], ns={"reference": "chain_idle", "expect": "differ"}))
    return out


def random_cptp(d: int, rng: np.random.Generator, n_kraus: int) -> list[np.ndarray]:
    g = rng.normal(size=(d * n_kraus, d)) + 1j * rng.normal(size=(d * n_kraus, d))
    q, _ = np.linalg.qr(g)
    return [q[k * d:(k + 1) * d, :] for k in range(n_kraus)]


def process_probes(rng: np.random.Generator, k: int, n_random: int) -> list[dict]:
    """Intervention sequences on a qubit: identity, projective Z branch, and random CP maps (random CPTP
    channels and single branches of random instruments, i.e. trace-decreasing maps)."""
    probes = [{"name": "identity", "maps": [[enc(I2)]] * k},
              {"name": "Z_plus_branches", "maps": [[enc((I2 + SZ) / 2)]] * k},
              {"name": "X_then_Y_unitaries", "maps": [[enc(SX)], [enc(rot((0, 1, 0), 0.9))]] + [[enc(SY)]] * (k - 2)}]
    for i in range(n_random):
        maps = []
        for _ in range(k):
            ks = random_cptp(2, rng, 3)
            maps.append([enc(m) for m in (ks if rng.random() < 0.5 else ks[:1])])
        probes.append({"name": f"random_{i}", "maps": maps})
    return probes


def s14_multi_time(p, rng: np.random.Generator) -> list[dict]:
    g = "S14_multi_time"
    slots = [float(x) for x in p["process_slots"]]
    k = len(slots) - 1
    sub = [("A", 2), ("B", 2), ("MB", 2)]
    psi = kron(partial(p["alpha"]), basis(2, 0)).reshape(-1)
    hb, db = _pseudomode("B", "MB", 5.0, 1.0, 1)
    h = hb + [term(SX, ["A"], 0.5), term(SZ, ["B"], 0.3)]
    probes = process_probes(rng, k, int(p["process_random_probes"]))
    mids = [round(0.5 * (a + b), 12) for a, b in zip(slots[:-1], slots[1:])]
    times = _lin(slots[-1], 19)
    obs = {"reduced": [["A"], ["B"], ["A", "B"]], "pairs": [["A", "B"]], "conditional_reduced": [["B"]]}
    variants = {
        "alice_idle": [],
        "alice_unitaries": [event(mids[0], "A", ["A"], "A_u0", unitary(SX)),
                            event(mids[1], "A", ["A"], "A_u1", unitary(rot((0, 1, 0), 1.1))),
                            event(mids[2], "A", ["A"], "A_u2", unitary(SZ))],
        "alice_measurements": [event(mids[0], "A", ["A"], "A_m0", projective(AXES["Z"])),
                               event(mids[1], "A", ["A"], "A_m1", projective(AXES["X"])),
                               event(mids[2], "A", ["A"], "A_m2", projective(AXES["Z"]))],
        "alice_channels": [event(mids[0], "A", ["A"], "A_c0", amplitude_damping(0.5)),
                           event(mids[1], "A", ["A"], "A_c1", depolarizing(0.4))],
    }
    out = []
    for name, evs in variants.items():
        out.append(make(g, name, sub, psi, times, hamiltonian=h, dissipators=db, events=evs, observe=obs,
                        process={"system": "B", "slots": slots, "probes": probes},
                        ns=None if name == "alice_idle" else {"reference": "alice_idle", "expect": "equal"}))
    hx = h + [term(0.5 * (kron(SX, SX) + kron(SY, SY)), ["A", "B"], 0.8)]
    out.append(make(g, "coupled_idle", sub, psi, times, hamiltonian=hx, dissipators=db, observe=obs, category=2,
                    process={"system": "B", "slots": slots, "probes": probes}))
    out.append(make(g, "coupled_alice_unitaries", sub, psi, times, hamiltonian=hx, dissipators=db,
                    events=variants["alice_unitaries"], observe=obs, category=2,
                    process={"system": "B", "slots": slots, "probes": probes},
                    ns={"reference": "coupled_idle", "expect": "differ"}))
    return out


GROUPS = ["S01_preparation", "S02_alice_measurement", "S03_alice_local_ops", "S04_bob_measurement", "S05_sequential",
          "S06_partial_measurement", "S07_lossy_measurement", "S08_depolarization", "S09_decoherence",
          "S10_amplitude_damping", "S11_phase_damping", "S12_local_environment", "S13_shared_mode", "S14_multi_time"]


def build_all(params: dict[str, Any], seed: int) -> list[dict]:
    p = dict(params)
    rng = np.random.default_rng(seed)
    builders = [s01_preparation, s02_alice_measurement, s03_alice_local_ops, s04_bob_measurement, s05_sequential,
                s06_partial_measurement, s07_lossy_measurement, s08_depolarization, s09_decoherence,
                s10_amplitude_damping, s11_phase_damping, s12_local_environment, s13_shared_mode]
    out = [s for b in builders for s in b(p)]
    return out + s14_multi_time(p, rng)
