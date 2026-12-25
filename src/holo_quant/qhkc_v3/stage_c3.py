"""Stage C3 of the v3 validation: open quantum systems (Markovian, non-Markovian, shared environments).

    PYTHONPATH=src python -m holo_quant.qhkc_v3.stage_c3 --config configs/qhkc_sim_v3_stage_c3.json --out DIR

Exact references: independent-boson model (Palma, Suominen & Ekert 1996; Breuer & Petruccione 2002, ch. 4),
hierarchical equations of motion (Tanimura & Kubo 1989; QuTiP HEOMSolver), the memory-kernel equation of the
damped Jaynes-Cummings model (Breuer & Petruccione 2002, sec. 10.1), Ising spin bath (Cucchietti et al. 2005).
|0> is the ground state; H_S = -omega0/2 Z.
"""
from __future__ import annotations

from . import common                                   # first: limits BLAS threads

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.integrate import quad

from ..qhkc_sim.correlations import entropy, mutual_information, trace_distance
from ..qhkc_sim.dynamics import Hamiltonian, Lindbladian, blp, unitary_propagator
from ..qhkc_sim.operators import SIGMA_MINUS, X, Y, Z, destroy, number, pauli_vector
from ..qhkc_sim.space import Space
from ..qhkc_sim.state import DensityMatrix, StateVector

PLUS = np.full((2, 2), 0.5, dtype=complex)
HOP = lambda a, b: np.kron(a.conj().T, b) + np.kron(a, b.conj().T)          # noqa: E731


# ====================================================================== O1, O2: independent-boson model
def bath(c, s):
    dw = c["omega_max"] / c["modes"]
    w = (np.arange(c["modes"]) + 0.5) * dw
    return w, np.sqrt(c["alpha"] * w ** s * c["cutoff"] ** (1 - s) * np.exp(-w / c["cutoff"]) * dw)


def dephasing(job) -> dict:
    """Coherence factor of a qubit, H = Z/2 sum g_k (b_k + b_k^+) + sum w_k b_k^+ b_k. The factor is a product
    over the modes, so every mode is simulated separately with qhkc_sim (qubit + truncated mode)."""
    c, s, temp = job
    t = np.linspace(0, c["t_end"], c["n_t"])
    w, g = bath(c, s)
    sim, largest = np.ones(t.size, dtype=complex), 0
    for wk, gk in zip(w, g):
        nbar = 1 / math.expm1(wk / temp) if temp else 0.0
        n = 12 + int(28 * nbar)
        largest = max(largest, n)
        p = (nbar / (1 + nbar)) ** np.arange(n + 1)
        space = Space([("Q", 2), ("M", n + 1)])
        a = destroy(n)
        h = Hamiltonian(space, [(gk / 2, np.kron(Z, a + a.conj().T), ("Q", "M")), (wk, number(n), ("M",))])
        u = unitary_propagator(h, 0.0, t[1])
        rho = DensityMatrix(np.kron(PLUS, np.diag(p / p.sum())), space)
        f = [1.0]
        for _ in t[1:]:
            rho = rho.apply_unitary(u, ("Q", "M"))
            f.append(2 * rho.ptrace("Q").matrix[0, 1])
        sim *= f
    coth = lambda x: 1 / math.tanh(x / (2 * temp)) if temp else 1.0          # noqa: E731
    disc = np.array([math.exp(-sum((gk / wk) ** 2 * (1 - math.cos(wk * x)) * coth(wk) for wk, gk in zip(w, g))) for x in t])
    dens = lambda x, tt: c["alpha"] * x ** (s - 2) * c["cutoff"] ** (1 - s) * math.exp(-x / c["cutoff"]) * coth(x) * (1 - math.cos(x * tt))   # noqa: E731
    cont = np.array([math.exp(-quad(dens, 0, 60, args=(tt,), limit=1000, epsabs=1e-11, points=[1, 5])[0]) for tt in t])
    return {"s": s, "temperature": temp, "max_n": largest, "err_modes": float(np.abs(sim - disc).max()),
            "err_continuum": float(np.abs(sim - cont).max()), "blp": blp(np.abs(sim)), "t": t.tolist(),
            "simulated": np.abs(sim).tolist(), "continuum": cont.tolist()}


# ====================================================================== O3, O4: HEOM
def heom(job) -> dict:
    import qutip as qt
    from qutip.solver.heom import BosonicBath, HEOMSolver

    c, g = job
    w0, lam = c["omega0"], c["lam"]
    t = np.linspace(0, c["t_end"], c["n_t"])
    r0 = 0.5 * (np.eye(2) + 0.6 * X + 0.3 * Y - 0.5 * Z)
    vk = [lam + 1j * w0, lam - 1j * w0]                   # C(t) = g^2 exp(-i w0 t - lam t) in real and imaginary parts
    bath_ = BosonicBath(qt.Qobj(X), [g * g / 2] * 2, vk, [-0.5j * g * g, 0.5j * g * g], vk)
    ref = {}
    for depth in (c["depth"] - 2, c["depth"]):
        solver = HEOMSolver(qt.Qobj(-0.5 * w0 * Z), bath_, max_depth=depth, options={"atol": 1e-11, "rtol": 1e-9, "nsteps": 10 ** 6, "progress_bar": ""})
        ref[depth] = np.array([x.full() for x in solver.run(qt.Qobj(r0), t).states])
    exact = ref[c["depth"]]
    out = {"g": g, "heom_depth_convergence": float(np.abs(exact - ref[c["depth"] - 2]).max())}
    for name, n in (("full", c["n_max"]), ("full, n_max - 2", c["n_max"] - 2), ("rwa", c["n_max"])):
        a = destroy(n)
        space = Space([("Q", 2), ("M", n + 1)])
        coupling = np.kron(X, a + a.conj().T) if name != "rwa" else HOP(SIGMA_MINUS, a)
        lind = Lindbladian(Hamiltonian(space, [(-0.5 * w0, Z, "Q"), (w0, number(n), "M"), (g, coupling, ("Q", "M"))]), [(2 * lam, a, "M")])
        rho = DensityMatrix(np.kron(r0, np.diag([1.0] + [0.0] * n)), space)
        st = np.array([x.ptrace("Q").matrix for x in lind.evolve(rho, list(t), method="ode", rtol=1e-10, atol=1e-12)])
        out[name] = float(np.abs(st - exact).max())
        if name != "full, n_max - 2":
            out[f"excited_{name}"] = st[:, 1, 1].real.tolist()
    return {**out, "t": t.tolist(), "excited_heom": exact[:, 1, 1].real.tolist()}


# ====================================================================== O5: memory kernel
def volterra(gamma0, lam, t_end, n) -> np.ndarray:
    """c'(t) = -int_0^t (gamma0 lam/2) exp(-lam (t - s)) c(s) ds: trapezoidal quadrature of the double integral
    c(t) = 1 - int_0^t K(t - s) c(s) ds with K(u) = (gamma0/2)(1 - exp(-lam u))."""
    h = t_end / n
    k = gamma0 / 2 * (1 - np.exp(-lam * h * np.arange(n + 1)))
    c = np.ones(n + 1)
    for i in range(1, n + 1):
        c[i] = 1 - h * (0.5 * k[i] * c[0] + k[i - 1:0:-1] @ c[1:i])          # K(0) = 0
    return c


def kernel(job) -> dict:
    c, gamma0 = job
    lam, t = c["lam"], np.linspace(0, c["t_end"], c["n_t"])
    space = Space([("Q", 2), ("M", 2)])
    a = destroy(1)
    lind = Lindbladian(Hamiltonian(space, [(math.sqrt(gamma0 * lam / 2), HOP(SIGMA_MINUS, a), ("Q", "M"))]), [(2 * lam, a, "M")])
    vac = np.diag([1.0, 0.0])
    st = {}
    for name, r in (("plus", PLUS), ("minus", 0.5 * (np.eye(2) - X)), ("excited", np.diag([0.0, 1.0])), ("ground", vac)):
        st[name] = np.array([x.ptrace("Q").matrix for x in lind.evolve(DensityMatrix(np.kron(r, vac), space), list(t))])
    n = (c["n_t"] - 1) * c["substeps"]
    v1, v2 = volterra(gamma0, lam, c["t_end"], n)[::c["substeps"]], volterra(gamma0, lam, c["t_end"], 2 * n)[::2 * c["substeps"]]
    cv = (4 * v2 - v1) / 3
    dist = np.array([trace_distance(x, y) for x, y in zip(st["plus"], st["minus"])])
    # dynamical maps (row-major superoperators) from the four simulated inputs; intermediate map P(t+dt, t)
    e01 = st["plus"] - 0.5 * (st["ground"] + st["excited"])                     # Re part input (|0><1| + |1><0|)/2
    maps = []
    for i in range(t.size):
        amp = 2 * e01[i][0, 1]
        s = np.zeros((4, 4), dtype=complex)
        s[:, 0], s[:, 3] = st["ground"][i].reshape(-1), st["excited"][i].reshape(-1)
        s[1, 1], s[2, 2] = amp, np.conj(amp)
        maps.append(s)
    agree, used = 0, 0
    for i in range(t.size - 1):
        if abs(np.linalg.det(maps[i])) < 1e-8 or abs(dist[i + 1] - dist[i]) < 1e-9:
            continue                                                             # singular map or numerically flat step
        p = maps[i + 1] @ np.linalg.inv(maps[i])
        choi = p.reshape(2, 2, 2, 2).transpose(2, 0, 3, 1).reshape(4, 4)
        used += 1
        agree += (np.linalg.eigvalsh(0.5 * (choi + choi.conj().T)).min() < -1e-10) == (dist[i + 1] > dist[i])
    return {"gamma0": gamma0, "err_population": float(np.abs(st["excited"][:, 1, 1].real - cv ** 2).max()),
            "err_coherence": float(np.abs(dist - np.abs(cv)).max()), "blp": blp(dist), "steps_used": used, "steps_agree": int(agree),
            "t": t.tolist(), "distance": dist.tolist(), "kernel": np.abs(cv).tolist()}


# ====================================================================== O6: spin baths
def spin_bath(job) -> dict:
    c, n = job
    t = np.linspace(0, c["t_end"], c["n_t"])
    names = [f"E{k}" for k in range(n)]
    space = Space.qubits("A", "B", *names)
    g = c["g_scale"] / math.sqrt(n) * (1 + 0.3 * np.cos(1.0 + 2.4 * np.arange(n)))
    pair = np.array([1, 0, 0, 1]) / math.sqrt(2)
    psi = pair
    for _ in names:
        psi = np.kron(psi, np.array([1, 1]) / math.sqrt(2))
    ising = unitary_propagator(Hamiltonian(space, [(gk, np.kron(Z, Z), ("B", e)) for gk, e in zip(g, names)]), 0, t[1])
    v = StateVector(psi, space)
    coh = [1.0]
    for _ in t[1:]:
        v = StateVector(ising @ v.vector, space, atol=1e-8)
        coh.append(2 * abs(np.vdot(v.vector.reshape(2, 2, -1)[0, 0], v.vector.reshape(2, 2, -1)[1, 1])))
    exact = np.abs(np.prod(np.cos(2 * np.outer(t, g)), axis=1))
    # flip-flop bath in a polarised state; Alice acts in the middle
    psi = np.kron(np.array([math.cos(0.4), 0, 0, math.sin(0.4)]), np.eye(2 ** n)[0])
    flip = unitary_propagator(Hamiltonian(space, [(gk, 0.5 * (np.kron(X, X) + np.kron(Y, Y)), ("B", e)) for gk, e in zip(g, names)]
                                          + [(0.4, X, "A")]), 0, t[1])
    half = t.size // 2
    rho = lambda vs, keep: sum(StateVectorReduced(x, space, keep) for x in vs)                 # noqa: E731
    runs = {}
    for act in ("idle", "unitary", "measurement"):
        vs, seq = [psi.astype(complex)], []
        for i in range(t.size):
            if i:
                vs = [flip @ x for x in vs]
            if i == half and act != "idle":
                ops = [pauli_vector((0.6, 0.0, 0.8))] if act == "unitary" else [(np.eye(2) + X) / 2, (np.eye(2) - X) / 2]
                vs = [np.kron(o, np.eye(space.dim // 2)) @ x for o in ops for x in vs]
            seq.append((rho(vs, "B"), rho(vs, "AB")))
        runs[act] = seq
    d = {a: [max(trace_distance(x[k], y[k]) for x, y in zip(runs[a], runs["idle"])) for k in (0, 1)] for a in ("unitary", "measurement")}
    pb = np.array([x[0][1, 1].real for x in runs["idle"]])
    return {"n": n, "err_ising": float(np.abs(np.array(coh) - exact).max()), "blp_ising": blp(coh),
            "max_d_bob": max(v[0] for v in d.values()), "min_d_joint": min(v[1] for v in d.values()),
            "bob_population_revival": float(blp(pb)), "t": t.tolist(), "coherence": coh}


def StateVectorReduced(psi, space, keep) -> np.ndarray:
    """rho_B or rho_AB of a (possibly unnormalised) vector on A, B, bath (Gram matrix)."""
    m = psi.reshape(2, 2, -1)
    m = m.reshape(4, -1) if keep == "AB" else np.moveaxis(m, 1, 0).reshape(2, -1)
    return m @ m.conj().T


# ====================================================================== O7, O8: who can influence whom
def model_table(c) -> dict[str, dict]:
    """name -> (space items after A, B; Hamiltonian terms; dissipators; interaction graph; expected signal)."""
    a = destroy(1)
    jc = HOP(SIGMA_MINUS, a)
    hop = HOP(a, a)
    ff = 0.5 * (np.kron(X, X) + np.kron(Y, Y))
    sm = np.kron(SIGMA_MINUS, np.eye(2)) + np.kron(np.eye(2), SIGMA_MINUS)
    zz = np.kron(Z, np.eye(2)) + np.kron(np.eye(2), Z)
    loc = [(0.3, SIGMA_MINUS, "B"), (0.1, Z, "B"), (0.2, SIGMA_MINUS, "A")]
    two = [("MA", 2), ("MB", 2)]
    return {
        "independent Markov baths": ([], [], loc, "A–bath_A; B–bath_B", False),
        "private pseudomodes (1 + 1)": (two, [(1.2, jc, ("A", "MA")), (1.2, jc, ("B", "MB"))], [(0.4, a, "MA"), (0.4, a, "MB")],
                                        "A–MA–bath_A; B–MB–bath_B", False),
        "private pseudomodes of Bob (3)": ([("M1", 2), ("M2", 2), ("M3", 2)],
                                           [(g, jc, ("B", m)) for g, m in ((1.0, "M1"), (0.7, "M2"), (0.4, "M3"))] + [(0.8, number(1), "M2"), (-0.8, number(1), "M3")],
                                           [(r, a, m) for r, m in ((0.4, "M1"), (0.2, "M2"), (0.1, "M3"))], "B–M1, B–M2, B–M3 (private); A alone", False),
        "private spin bath of Bob (3)": ([("E1", 2), ("E2", 2), ("E3", 2)], [(g, ff, ("B", e)) for g, e in ((1.0, "E1"), (0.7, "E2"), (0.5, "E3"))], [],
                                         "B–E1, B–E2, B–E3; A alone", False),
        "collective pure dephasing": ([], [], [(0.3, zz, ("A", "B"))], "A and B – one bath, L = Z_A + Z_B", False),
        "collective decay": ([], [], [(0.5, sm, ("A", "B"))], "A and B – one bath, L = s_A + s_B", True),
        "exchange coupling": ([], [(0.5, ff, ("A", "B"))], loc, "A–B directly", True),
        "shared mode": ([("M", 2)], [(1.0, jc, ("A", "M")), (1.0, jc, ("B", "M"))], [(0.4, a, "M")], "A–M–B", True),
        "chain through 2 modes": ([("M1", 2), ("M2", 2)], [(1.0, jc, ("A", "M1")), (1.0, hop, ("M1", "M2")), (1.0, jc, ("B", "M2"))],
                                  [(0.2, a, "M1"), (0.2, a, "M2")], "A–M1–M2–B", True),
    }


def model(job) -> dict:
    c, name = job
    extra, ham, diss, graph, expected = model_table(c)[name]
    space = Space([("A", 2), ("B", 2)] + extra)
    t = list(np.linspace(0, c["t_end"], c["n_t"]))
    pair = np.array([math.cos(c["alpha"]), 0, 0, math.sin(c["alpha"])], dtype=complex)
    rest = np.eye(space.dim // 4)[0]
    if "spin bath" in name:                                                    # a bath that can both give and take excitations
        rest = np.eye(space.dim // 4)[1]
    rho = DensityMatrix.pure(np.kron(pair, rest), space)
    lind = Lindbladian(Hamiltonian(space, ham), diss)
    ev = lambda r: lind.evolve(r, t, method="ode", rtol=1e-11, atol=1e-13)         # noqa: E731
    idle, flip = ev(rho), ev(rho.apply_unitary(X, "A"))
    p = [np.diag([1.0, 0.0]), np.diag([0.0, 1.0])]
    branches = [ev(rho.apply_kraus([k], "A")) for k in p]
    meas = [DensityMatrix(x.matrix + y.matrix, space, validate=False) for x, y in zip(*branches)]
    dist = lambda x, y, k: max(trace_distance(i.ptrace(k), j.ptrace(k)) for i, j in zip(x, y))        # noqa: E731
    mi = lambda r: mutual_information(r.normalized(), "A", "B")                    # noqa: E731
    holevo = max(entropy(DensityMatrix(0.5 * (i.ptrace("B").matrix + j.ptrace("B").matrix), Space([("B", 2)]), validate=False))
                 - 0.5 * (entropy(i.ptrace("B")) + entropy(j.ptrace("B"))) for i, j in zip(idle, flip))
    cond = max(trace_distance(b.normalized().ptrace("B"), i.ptrace("B")) for br in branches for b, i in zip(br, idle))
    return {"model": name, "graph": graph, "expected_signal": expected, "dim": space.dim,
            "joint_flip": dist(idle, flip, ("A", "B")), "bob_flip": dist(idle, flip, ("B",)),
            "joint_measurement": dist(idle, meas, ("A", "B")), "bob_measurement": dist(idle, meas, ("B",)),
            "mutual_information_change": max(abs(mi(i) - mi(m)) for i, m in zip(idle, meas)), "bob_conditional": cond,
            "holevo_bits": float(max(holevo, 0.0)), "physicality": min(x.physicality()["min_eigenvalue"] for x in idle + flip)}


def chain(c) -> list[dict]:
    out = []
    a = destroy(1)
    for L in c["lengths"]:
        names = ["A"] + [f"M{i}" for i in range(L)] + ["B"]
        space = Space.qubits(*names)
        h = Hamiltonian(space, [(1.0, HOP(a, a), (x, y)) for x, y in zip(names[:-1], names[1:])])     # excitation hopping
        psi = {s: np.eye(space.dim)[s * space.dim // 2] for s in (0, 1)}
        d = []
        for t in c["times"]:
            u = unitary_propagator(h, 0, t)
            r = [StateVector(u @ v, space, atol=1e-9).to_density().ptrace("B") for v in psi.values()]
            d.append(trace_distance(*r))
        out.append({"length": L, "distance": d, "slope": math.log(d[1] / d[0]) / math.log(c["times"][1] / c["times"][0]), "expected": 2 * (L + 1)})
    return out


def _call(job):
    f, arg = job
    return globals()[f](arg)


def run(cfg: dict):
    dc, hc, kc, sc, mc = (cfg[k] for k in ("dephasing", "heom", "kernel", "spin_bath", "models"))
    jobs = ([("spin_bath", (sc, n)) for n in reversed(sc["n"])] + [("dephasing", (dc, s, T)) for T in reversed(dc["temperatures"]) for s in dc["s"]]
            + [("heom", (hc, g)) for g in hc["g"]] + [("model", (mc, n)) for n in model_table(mc)] + [("kernel", (kc, g)) for g in kc["gamma0"]])
    with ProcessPoolExecutor(4) as ex:
        done = list(ex.map(_call, jobs))
    r = {k: [d for (f, _), d in zip(jobs, done) if f == k] for k in ("dephasing", "heom", "kernel", "spin_bath", "model")}
    r["chain"] = chain(cfg["chain"])
    weak, strong = sorted(r["kernel"], key=lambda x: x["gamma0"])
    lo, hi = min(r["heom"], key=lambda x: x["g"]), max(r["heom"], key=lambda x: x["g"])
    cold = {d["s"]: d["blp"] for d in r["dephasing"] if d["temperature"] == 0}
    bob = lambda m: max(m["bob_flip"], m["bob_measurement"])                       # noqa: E731
    verdict = {
        "O1": all(d["err_modes"] <= dc["tol_modes"] and d["err_continuum"] <= dc["tol_continuum"] for d in r["dephasing"]),
        "O2": cold[1.0] <= 1e-6 and cold[3.0] > 1e-3,
        "O3": all(h["full"] <= hc["tol"] for h in r["heom"]), "O4": lo["rwa"] < 0.05 and hi["rwa"] > 0.1,
        "O5": all(max(k["err_population"], k["err_coherence"]) <= kc["tol"] and k["steps_agree"] == k["steps_used"] for k in r["kernel"])
        and weak["blp"] <= 1e-6 and strong["blp"] > 0.1,
        "O6": all(s["err_ising"] <= sc["tol"] and s["max_d_bob"] <= sc["tol"] and s["min_d_joint"] > 0.1 for s in r["spin_bath"]),
        "O7": all(bob(m) > mc["min_differ"] if m["expected_signal"] else bob(m) <= mc["tol_equal"] for m in r["model"])
        and next(m for m in r["model"] if m["model"] == "collective pure dephasing")["joint_flip"] > 0.1,
        "O8": all(abs(x["slope"] - x["expected"]) <= cfg["chain"]["tol_slope"] for x in r["chain"])}
    return {**r, "verdict": verdict}, {}


def figures(res, arrays, out) -> None:
    fig, (a, b, c) = common.axes(3, 4.6)
    for i, d in enumerate(res["dephasing"]):
        lab = f"s = {d['s']:g}, T = {d['temperature']:g}"
        a.plot(d["t"], d["continuum"], color=common.COLORS[i], lw=1.8, label=lab)
        a.plot(d["t"][::3], d["simulated"][::3], common.MARKERS[i], color=common.COLORS[i], ms=4)
    a.set(xlabel="time (1/cutoff)", ylabel="coherence", title="Exact dephasing (lines) and simulator (marks)", ylim=(0, 1.02))
    h = max(res["heom"], key=lambda x: x["g"])
    b.plot(h["t"], h["excited_heom"], color=common.COLORS[0], lw=1.8, label="HEOM (QuTiP)")
    b.plot(h["t"][::2], h["excited_full"][::2], "o", color=common.COLORS[0], ms=4, label="simulator, full coupling")
    b.plot(h["t"], h["excited_rwa"], color=common.COLORS[1], lw=1.8, ls="--", label="simulator, rotating-wave approx.")
    b.set(xlabel="time (1/omega0)", ylabel="excited population", title=f"Damped mode, g = {h['g']:g} omega0")
    for i, k in enumerate(res["kernel"]):
        c.plot(k["t"], k["kernel"], color=common.COLORS[i], lw=1.8, label=f"memory kernel, gamma0/lambda = {k['gamma0']:g}")
        c.plot(k["t"][::6], k["distance"][::6], common.MARKERS[i], color=common.COLORS[i], ms=4)
    c.set(xlabel="time (1/lambda)", ylabel="trace distance", title="Information backflow")
    for x in (a, b, c):
        x.legend(frameon=False, fontsize=8)
    fig.savefig(out / "open_systems.png", dpi=150)


def report(res: dict) -> str:
    e = lambda x: f"{x:.1e}"                                                        # noqa: E731
    L = ["# QHKC-sim v3, этап C3: таблицы прогона", "", f"Коммит `{res['commit']}`, {res['seconds']:.0f} с.", "", "## Предсказания", ""]
    L += common.verdict_table(res["config"]["predictions"], res["verdict"])
    L += ["", "## Чистая дефазировка (точная модель)", "", "| s | T | наибольшее n_max | против дискретной формулы | против интеграла | BLP |", "|---|---|---|---|---|---|"]
    L += [f"| {d['s']:g} | {d['temperature']:g} | {d['max_n']} | {e(d['err_modes'])} | {e(d['err_continuum'])} | {d['blp']:.4f} |" for d in res["dephasing"]]
    L += ["", "## Затухающая мода против HEOM (max |Δρ|)", "", "| g/ω₀ | полная связь | то же, n_max − 2 | вращающаяся волна | сходимость HEOM по глубине |", "|---|---|---|---|---|"]
    L += [f"| {h['g']:g} | {e(h['full'])} | {e(h['full, n_max - 2'])} | {e(h['rwa'])} | {e(h['heom_depth_convergence'])} |" for h in res["heom"]]
    L += ["", "## Ядро памяти", "", "| γ₀/λ | населённость | когерентность | BLP | шагов: CP-делимость согласна с BLP |", "|---|---|---|---|---|"]
    L += [f"| {k['gamma0']:g} | {e(k['err_population'])} | {e(k['err_coherence'])} | {k['blp']:.4f} | {k['steps_agree']} из {k['steps_used']} |" for k in res["kernel"]]
    L += ["", "## Спиновые бани Боба", "", "| N | против формулы | BLP когерентности | возвраты населённости | max D(ρ_B) от Алисы | min D(ρ_AB) |", "|---|---|---|---|---|---|"]
    L += [f"| {s['n']} | {e(s['err_ising'])} | {s['blp_ising']:.3f} | {s['bob_population_revival']:.3f} | {e(s['max_d_bob'])} | {s['min_d_joint']:.2f} |" for s in sorted(res["spin_bath"], key=lambda x: x["n"])]
    L += ["", "## Кто с кем взаимодействует и что меняет Алиса", "",
          "Действия: переворот X и измерение Z. Наибольшее по времени.", "",
          "| Модель | Связи | D(ρ_AB): X | D(ρ_AB): изм. | ΔI(A:B) | ρ_B при известном исходе | D(ρ_B): X | D(ρ_B): изм. | информация Боба (Холево), бит |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {m['model']} | {m['graph']} | {m['joint_flip']:.2f} | {m['joint_measurement']:.2f} | {m['mutual_information_change']:.2f} | {m['bob_conditional']:.2f} | "
          f"{e(m['bob_flip'])} | {e(m['bob_measurement'])} | {e(m['holevo_bits'])} |" for m in res["model"]]
    L += ["", "## Цепочка из L промежуточных мод", "", "| L | наклон log D(ρ_B) по log t | ожидание 2(L+1) |", "|---|---|---|"]
    L += [f"| {x['length']} | {x['slope']:.3f} | {x['expected']} |" for x in res["chain"]]
    return "\n".join(L + ["", "![open systems](open_systems.png)", ""])


if __name__ == "__main__":
    common.study_main(__doc__, run, report, figures)
