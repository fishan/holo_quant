"""Stage C4 of the v3 validation: multi-time dynamics of Bob's system.

    PYTHONPATH=src python -m holo_quant.qhkc_v3.stage_c4 --config configs/qhkc_sim_v3_stage_c4.json --out DIR

Certificate (proof in docs/qhkc_sim_v3/MULTI_TIME_DYNAMICS.md). Let T_j be the map of the whole system over
segment j (Alice's operations included) and R = Tr_A. If R T_j = L_j R with maps L_j of (Bob + his
environment) that do not depend on Alice's choice, then for ANY number of slots and ANY interventions of Bob
his outputs do not depend on that choice (induction over the segments; Bob's interventions commute with R).
Both conditions are linear equations on finite matrices, checked here for the superoperators produced by
qhkc_sim -- nothing about no-signalling is put in by hand.
"""
from __future__ import annotations

from . import check_seed, common                       # common first: limits BLAS threads

import math
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares

from ..qhkc_sim import channels as ch
from ..qhkc_sim.correlations import trace_distance
from ..qhkc_sim.dynamics import Hamiltonian, Lindbladian
from ..qhkc_sim.evolution import Scenario, segment_superoperator
from ..qhkc_sim.interaction import Protocol, Pulse, exchange, window
from ..qhkc_sim.operators import SIGMA_MINUS, X, Z, destroy
from ..qhkc_sim.process_tensor import DilatedProcess, memory
from ..qhkc_sim.space import Space
from ..qhkc_sim.state import DensityMatrix
from .stage_c12 import random_unitary

UNITS = [np.outer(np.eye(2)[i], np.eye(2)[o]) for o in range(2) for i in range(2)]       # |i><o|, index 2 o + i


# ---------------------------------------------------------------------- scenario
def scenario(c, protocol=None, j=0.0, register=False) -> Scenario:
    n = c["mode"]["n_max"]
    items = [("A", 2)] + ([("RA", 2)] if register else []) + [("B", 2), ("MB", n + 1)]
    space = Space(items)
    pair = np.array([math.cos(c["alpha"]), 0, 0, math.sin(c["alpha"])]).reshape(2, 2)
    psi = np.zeros(space.dims, dtype=complex)
    psi[(slice(None), 0, slice(None), 0) if register else (slice(None), slice(None), 0)] = pair
    a = destroy(n)
    g = math.sqrt(c["mode"]["gamma0"] * c["mode"]["lam"] / 2)
    jc = np.kron(SIGMA_MINUS.conj().T, a) + np.kron(SIGMA_MINUS, a.conj().T)
    alice = ("A", "RA") if register else ("A",)
    return Scenario(DensityMatrix.pure(psi.reshape(-1), space), [protocol or Protocol("A", alice), Protocol("B", ("B", "MB"))],
                    [(0.5, X, "A"), (c["drive_B"], X, "B"), (0.3, Z, "B"), (g, jc, ("B", "MB"))],
                    [(2 * c["mode"]["lam"], a, "MB"), (0.2, SIGMA_MINUS, "A"), (0.1, SIGMA_MINUS, "B")],
                    [exchange(j, "A", "B", "xy")] if j else [])


def strategies(c, rng, register: bool) -> dict[str, Protocol]:
    """Alice's actions inside one segment (0, dt); with a register she may keep quantum memory between segments."""
    dt, subs = c["dt"], ("A", "RA") if register else ("A",)
    d = 2 ** len(subs)
    mid = dt / 2
    f, bps = window(3.0, 0.1 * dt, 0.7 * dt)
    out = {
        "idle": Protocol("A", subs),
        "flip": Protocol("A", subs, operations=[(mid, X, "A", "flip")]),
        "measure and reset": Protocol("A", subs, operations=[(mid, ch.replacement(np.diag([0.0, 1.0]), 2), "A", "reset")]),
        "pulse": Protocol("A", subs, pulses=[(Pulse(6.0, 0.2 * dt, 0.5 * dt, "y", "square", detuning=1.5), "A")]),
        "monitoring": Protocol("A", subs, dissipators=[(f, Z, "A", bps)]),
    }
    for i in range(c["strategies_random"]):
        kind = ("unitary", "channel", "instrument")[i % 3]
        op = (random_unitary(rng, d) if kind == "unitary" else ch.random_channel(d, d, rng, 4) if kind == "channel"
              else ch.random_instrument(d, rng, 3, 2))
        out[f"random {kind} {i}"] = Protocol("A", subs, operations=[(mid, op, subs, f"r{i}")])
    if register:                                          # measure A, store the outcome in RA, act on A by the stored value
        p0, p1 = np.diag([1.0, 0.0]), np.diag([0.0, 1.0])
        v = random_unitary(rng, 2)
        out["feed-forward through the register"] = Protocol("A", subs, operations=[
            (0.3 * dt, ch.Channel([np.kron(np.eye(2), p0) + np.kron(v, p1)]), subs, "use"),
            (0.6 * dt, ch.Instrument([[np.kron(p0, np.eye(2))], [np.kron(p1, X)]]), subs, "store")])
    return out


# ---------------------------------------------------------------------- certificate
def certificate(t: np.ndarray, da: int, db: int) -> tuple[np.ndarray, float]:
    """(L, max |R T - L R|) for a row-major superoperator T on A (first factor, dim da) (x) rest (dim db)."""
    d = da * db
    rt = np.einsum("aiajmn->ijmn", t.reshape(da, db, da, db, d, d)).reshape(db * db, d * d)
    m = rt.reshape(db * db, da, db, da, db)
    lam = np.einsum("xaiaj->xij", m) / da                        # action on (I/da) (x) X
    full = np.einsum("xij,ab->xaibj", lam, np.eye(da))           # L R
    return lam.reshape(db * db, db * db), float(np.abs(m - full).max())


def cert_job(job) -> dict:
    c, name, register = job
    rng = np.random.default_rng(check_seed(c["seeds"]["strategies"]))
    s = scenario(c, strategies(c, rng, register)[name], register=register)
    t = segment_superoperator(s, 0.0, c["dt"])
    lam, res = certificate(t, 4 if register else 2, s.space.dim // (4 if register else 2))
    return {"strategy": name, "register": register, "residual": res, "lam": lam}


# ---------------------------------------------------------------------- process tensors by direct contraction
def comb(rho0, steps, dims, axis, first=None) -> np.ndarray:
    """Upsilon as a tensor [slot_0, ..., slot_{K-1}, out, out'], slot index = (o, i, o', i') of the matrix-unit
    intervention X -> |i><o| X |o'><i'|. ``first``: only this value of slot_0 (streaming)."""
    left, d, right = int(np.prod(dims[:axis])), dims[axis], int(np.prod(dims[axis + 1:]))
    D, K, r = left * d * right, len(steps), left * right
    rho = np.asarray(rho0).reshape(left, d, right, left, d, right).transpose(1, 4, 0, 2, 3, 5).reshape(1, d * d, r * r)
    perm = np.arange(D * D).reshape(left, d, right, left, d, right).transpose(1, 4, 0, 2, 3, 5).reshape(-1)
    x = rho                                                  # [history, (s, s'), environment]
    for j, t in enumerate(steps):
        s = t[np.ix_(perm, perm)].reshape(d * d, r * r, d * d, r * r)
        if j == K - 1:
            s = np.einsum("aebf,e->abf", s, np.eye(r).reshape(-1))          # trace the environment before the last growth
            y = np.einsum("hof,aif->hoia", x, s, optimize=True)
        else:
            y = np.einsum("hof,aeif->hoiae", x, s, optimize=True)
        # y[h, (o,o'), (i,i'), ...] -> slot index (o, i, o', i')
        y = y.reshape((-1, d, d, d, d) + y.shape[3:]).swapaxes(2, 3).reshape((-1, d ** 4) + y.shape[3:])
        if j == 0 and first is not None:
            y = y[:, first:first + 1]
        x = y.reshape((-1,) + y.shape[2:])
    return x / d ** K


def as_matrix(x: np.ndarray, K: int) -> np.ndarray:
    n = 2 * K + 1
    t = x.reshape((2,) * (4 * K + 2))
    row = [i for k in range(K) for i in (4 * k, 4 * k + 1)] + [4 * K]
    col = [i for k in range(K) for i in (4 * k + 2, 4 * k + 3)] + [4 * K + 1]
    return t.transpose(row + col).reshape(2 ** n, 2 ** n)


def tdist(a, b) -> float:
    m = a - b
    return float(0.5 * np.abs(np.linalg.eigvalsh(0.5 * (m + m.conj().T))).sum())


def segment_maps(c, plan: list[str], j=0.0) -> tuple[Scenario, list[np.ndarray]]:
    rng = np.random.default_rng(check_seed(c["seeds"]["strategies"]))
    st = strategies(c, rng, False)
    maps = {n: segment_superoperator(scenario(c, st[n], j), 0.0, c["dt"]) for n in set(plan)}
    return scenario(c, None, j), [maps[n] for n in plan]


PLANS = {"idle": ["idle"], "repeated flips": ["flip"], "mixed": ["random unitary 0", "measure and reset", "random instrument 2", "pulse", "monitoring", "random channel 1"]}


def plan_of(name: str, K: int) -> list[str]:
    p = PLANS[name]
    return [p[i % len(p)] for i in range(K)]


def process_job(job) -> dict:
    c, K, j = job
    base, m0 = segment_maps(c, plan_of("idle", K), j)
    dims = list(base.space.dims)
    out = {"K": K, "J": j}
    for name in ("repeated flips", "mixed"):
        _, m1 = segment_maps(c, plan_of(name, K), j)
        if K >= c["chunk_K"]:
            hs, big = 0.0, 0.0
            for f in range(16):
                d = comb(base.initial.matrix, m1, dims, 1, f) - comb(base.initial.matrix, m0, dims, 1, f)
                hs, big = hs + float(np.vdot(d, d).real), max(big, float(np.abs(d).max()))
            out[name] = {"hilbert_schmidt": math.sqrt(hs), "max_element": big}
        else:
            a, b = (as_matrix(comb(base.initial.matrix, m, dims, 1), K) for m in (m1, m0))
            out[name] = {"trace_distance": tdist(a, b), "trace": float(np.trace(a).real), "min_eigenvalue": float(np.linalg.eigvalsh(0.5 * (a + a.conj().T)).min())}
    if K <= 3 and j == 0:
        ref = DilatedProcess.from_superoperators(base.initial, "B", segment_maps(c, plan_of("mixed", K))[1]).choi().matrix
        out["vs_swap_construction"] = float(np.abs(a_mixed(c, K, dims, base) - ref).max())
    return out


def a_mixed(c, K, dims, base):
    return as_matrix(comb(base.initial.matrix, segment_maps(c, plan_of("mixed", K))[1], dims, 1), K)


def sequences(job) -> dict:
    """Bob's random intervention sequences on long processes."""
    c, K = job
    rng = np.random.default_rng([check_seed(c["seeds"]["sequences"]), K])
    base, m0 = segment_maps(c, plan_of("idle", K))
    others = {n: segment_maps(c, plan_of(n, K))[1] for n in ("repeated flips", "mixed")}
    worst, spread, D = 0.0, [], base.space.dim
    for _ in range(c["sequences"]):
        ops = [ch.random_instrument(2, rng, 2, 1).branches[0] if rng.random() < 0.3 else ch.random_channel(2, 2, rng, 2) for _ in range(K)]

        def out(maps):
            r, logp = base.initial, 0.0
            for op, m in zip(ops, maps):
                r = r.apply_kraus(op.kraus, "B")
                r = DensityMatrix((m @ r.matrix.reshape(-1)).reshape(D, D), base.space, validate=False)
                logp += math.log(r.trace())
                r = r.normalized()                           # keep the branch probability separately (avoids underflow)
            return r.ptrace("B"), logp

        r0, l0 = out(m0)
        spread.append(r0.matrix[1, 1].real)
        for m in others.values():
            r, l1 = out(m)
            worst = max(worst, trace_distance(r, r0), abs(l1 - l0))
    return {"K": K, "sequences": c["sequences"], "max_difference": worst, "output_spread": float(np.std(spread))}


# ---------------------------------------------------------------------- controls and memory representation
def parity_control(K: int) -> dict:
    """Bob receives K bits; K - 1 are random, the last is their parity XOR Alice's bit a. Alice's bit enters
    Bob's memory E through a physical link (CNOT A -> E), so this is category 2 by construction."""
    space = Space.qubits("A", "B", "E")
    cn = np.eye(4)[[0, 1, 3, 2]]                               # CNOT, first factor controls
    I2 = np.eye(2)
    flip = [math.sqrt(0.5) * np.kron(I2, I2), math.sqrt(0.5) * np.kron(X, X)]          # a random bit into B, its parity into E
    fresh = [np.kron(np.outer(I2[0], I2[i]), I2) for i in range(2)]                      # B -> |0>
    random_bit = [np.kron(I2, f @ r) for f in flip for r in fresh]                        # on (A, (B, E))
    link = np.einsum("abcd,ef->aebcfd", cn.reshape(2, 2, 2, 2), I2).reshape(8, 8)        # CNOT A -> E
    give = [np.kron(I2, np.eye(4)[[0, 3, 2, 1]] @ r) for r in fresh]                      # B := E (CNOT E -> B after reset)
    combs = []
    for a in (0, 1):
        rho = DensityMatrix.pure(np.eye(8)[4 * a], space)
        steps = [ch.Channel(random_bit)] * (K - 2) + [ch.Channel(random_bit).then(ch.Channel([link]))] + [ch.Channel(give)]
        combs.append(DilatedProcess(rho, "B", steps).choi())
    outs = [f"o{i}" for i in range(1, K)] + ["out"]              # what Bob receives at times 1..K
    sub = {n: max(trace_distance(*(u.ptrace(s) for u in combs)) for s in combinations(outs, n)) for n in range(1, K + 1)}
    return {"K": K, "by_number_of_times": sub}


def memory_job(job) -> dict:
    """Process tensor of (B, MB) alone, undriven, for mode truncations n = 1 .. K + 1."""
    c, K = job
    r = {}
    for n in range(1, K + 2):
        a = destroy(n)
        g = math.sqrt(c["mode"]["gamma0"] * c["mode"]["lam"] / 2)
        space = Space([("B", 2), ("MB", n + 1)])
        h = Hamiltonian(space, [(g, np.kron(SIGMA_MINUS.conj().T, a) + np.kron(SIGMA_MINUS, a.conj().T), ("B", "MB"))])
        t = Lindbladian(h, [(2 * c["mode"]["lam"], a, "MB")]).propagator(0, c["dt"])
        r[n] = as_matrix(comb(np.kron(np.eye(2) / 2, np.diag([1.0] + [0.0] * n)), [t] * K, [2, n + 1], 0), K)
    from ..qhkc_sim.space import Space as Sp

    legs = Sp([(f"{x}{k}", 2) for k in range(K) for x in "oi"] + [("out", 2)])
    ref = r[K + 1]
    return {"K": K, "distance_to_exact": {n: tdist(m, ref) for n, m in r.items()},
            "memory_bits": {n: memory(DensityMatrix(m, legs, validate=False), K) for n, m in r.items()}}


def coarse_memory(c) -> dict:
    """Does a single effective mode lose multi-time information? Two-mode bath, one mode fitted to its
    single-excitation amplitude G(t); measured (no criterion): one-time error and process-tensor distance."""
    ts = np.linspace(0, 3 * c["dt"], 61)
    modes = [(1.3, 0.3, 1.5), (0.9, 0.6, -2.0)]                 # coupling, amplitude decay rate, detuning

    def gen(ms):
        k = len(ms)
        m = np.zeros((k + 1, k + 1), dtype=complex)
        for i, (g, lam, d) in enumerate(ms, 1):
            m[0, i] = m[i, 0] = -1j * g
            m[i, i] = -lam - 1j * d
        return m

    from scipy.linalg import expm
    amp = lambda ms: np.array([expm(gen(ms) * t)[0, 0] for t in ts])                # noqa: E731
    target = amp(modes)
    err = lambda p: (lambda z: np.concatenate([z.real, z.imag]))(amp([tuple(p)]) - target)           # noqa: E731
    fit = min((least_squares(err, x0) for x0 in ([1.5, 0.5, 0.0], [1.0, 1.0, 1.0], [2.0, 0.3, -1.0])), key=lambda f: f.cost)

    def ups(ms, K, n=3):
        names = [f"M{i}" for i in range(len(ms))]
        a = destroy(n)
        space = Space([("B", 2)] + [(x, n + 1) for x in names])
        h, dis = Hamiltonian(space), []
        for x, (g, lam, d) in zip(names, ms):
            h.add(g, np.kron(SIGMA_MINUS.conj().T, a) + np.kron(SIGMA_MINUS, a.conj().T), ("B", x))
            h.add(d, a.conj().T @ a, x)
            dis.append((2 * lam, a, x))
        t = Lindbladian(h, dis).propagator(0, c["dt"])
        rest = np.zeros(space.dim // 2)
        rest[0] = 1.0
        return as_matrix(comb(np.kron(np.eye(2) / 2, np.diag(rest)), [t] * K, list(space.dims), 0), K)

    return {"fitted_mode": [float(x) for x in fit.x], "max_error_one_time_amplitude": float(np.abs(amp([tuple(fit.x)]) - target).max()),
            "process_distance": {K: tdist(ups(modes, K), ups([tuple(fit.x)], K)) for K in (1, 2, 3)}}


# ---------------------------------------------------------------------- study
def _call(job):
    f, arg = job
    return globals()[f](arg)


def run(cfg: dict):
    c = cfg
    rng = np.random.default_rng(check_seed(c["seeds"]["strategies"]))
    names = {r: list(strategies(c, rng, r)) for r in (False, True)}
    jobs = ([("cert_job", (c, n, r)) for r in (True, False) for n in names[r]] + [("process_job", (c, c["chunk_K"], 0.0))]
            + [("process_job", (c, K, 0.0)) for K in reversed(c["full_K"])] + [("sequences", (c, K)) for K in c["long_K"]]
            + [("process_job", (c, K, j)) for K in c["full_K"][:4] for j in c["couplings"]]
            + [("memory_job", (c, K)) for K in reversed(c["memory_K"])] + [("coarse_memory", c)])
    with ProcessPoolExecutor(4) as ex:
        done = list(ex.map(_call, jobs, chunksize=1))
    get = lambda f: [d for (n, _), d in zip(jobs, done) if n == f]                   # noqa: E731
    certs = get("cert_job")
    lam0 = {r: next(x["lam"] for x in certs if x["register"] == r and x["strategy"] == "idle") for r in (False, True)}
    cert = [{"strategy": x["strategy"], "register": x["register"], "residual": x["residual"],
             "bob_map_vs_idle": float(np.abs(x["lam"] - lam0[x["register"]]).max())} for x in certs]
    proc = get("process_job")
    local = [p for p in proc if p["J"] == 0]
    coupled = [p for p in proc if p["J"] > 0]
    resid = {}
    for j in c["couplings"]:
        s = scenario(c, None, j)
        resid[j] = certificate(segment_superoperator(s, 0.0, c["dt"]), 2, s.space.dim // 2)[1]
    par, mem, seqs = parity_control(c["parity_K"]), sorted(get("memory_job"), key=lambda x: x["K"]), get("sequences")
    tol, js = c["tol"], c["couplings"]
    dist = {(p["K"], p["J"]): p["repeated flips"]["trace_distance"] for p in coupled}
    slope = lambda f: (math.log10(f(js[2])) - math.log10(f(js[0]))) / (math.log10(js[2]) - math.log10(js[0]))        # noqa: E731
    Ks = sorted({p["K"] for p in coupled})
    verdict = {
        "M1": all(max(x["residual"], x["bob_map_vs_idle"]) <= tol for x in cert),
        "M2": all(v <= tol for p in local for n in ("repeated flips", "mixed") for q, v in p[n].items() if q in ("trace_distance", "hilbert_schmidt")),
        "M3": all(s["max_difference"] <= tol for s in seqs),
        "M4": all(p["vs_swap_construction"] <= 1e-12 for p in local if "vs_swap_construction" in p),
        "M5": abs(slope(lambda j: resid[j]) - 1) < 0.05 and all(abs(slope(lambda j, K=K: dist[K, j]) - 1) < 0.05 for K in Ks)
        and resid[js[0]] > 10 * tol and all(dist[K, js[0]] > 10 * tol for K in Ks)
        and all(dist[b, j] >= dist[a, j] * (1 - 1e-6) for j in js for a, b in zip(Ks[:-1], Ks[1:])),
        "M6": all(v <= tol for n, v in par["by_number_of_times"].items() if n < par["K"]) and abs(par["by_number_of_times"][par["K"]] - 1) <= tol,
        "M7": all(m["distance_to_exact"][m["K"]] <= 1e-12 and (m["K"] == 1 or m["distance_to_exact"][m["K"] - 1] > 1e-9) for m in mem)}
    return {"certificate": cert, "process": proc, "coupling_residual": {str(k): v for k, v in resid.items()}, "sequences": seqs,
            "parity": par, "memory": mem, "coarse_memory": get("coarse_memory")[0], "verdict": verdict}, {}


def figures(res, arrays, out) -> None:
    fig, (a, b, c) = common.axes(3, 4.6)
    loc = sorted((p for p in res["process"] if p["J"] == 0 and "trace_distance" in p["mixed"]), key=lambda p: p["K"])
    a.semilogy([p["K"] for p in loc], [max(p["mixed"]["trace_distance"], 1e-17) for p in loc], "o-", color=common.COLORS[0], lw=1.8, label="no A-B link")
    for i, j in enumerate(x for x in res["config"]["couplings"] if x <= 1e-2):
        r = sorted((p for p in res["process"] if p["J"] == j), key=lambda p: p["K"])
        a.semilogy([p["K"] for p in r], [p["repeated flips"]["trace_distance"] for p in r], common.MARKERS[i + 1] + "-", color=common.COLORS[i + 1], lw=1.8, label=f"coupling J = {j:g}")
    a.set(xlabel="number of slots K", ylabel="trace distance of Bob's process", title="Alice acts vs. Alice idle", xticks=range(1, 6))
    p = res["parity"]["by_number_of_times"]
    b.bar([str(k) for k in p], list(p.values()), color=common.COLORS[0], width=0.6)
    b.set(xlabel="number of Bob's times looked at together", ylabel="distance (Alice's bit 0 vs 1)", title="Signal hidden in the parity")
    for i, m in enumerate(res["memory"]):
        d = {int(k): v for k, v in m["distance_to_exact"].items() if int(k) <= m["K"]}
        c.semilogy(list(d), [max(v, 1e-17) for v in d.values()], common.MARKERS[i] + "-", color=common.COLORS[i], lw=1.8, label=f"K = {m['K']}")
    c.set(xlabel="mode truncation n_max", ylabel="distance to the exact process", title="Memory representation", xticks=range(1, 6))
    for x in (a, c):
        x.legend(frameon=False, fontsize=8)
    fig.savefig(out / "multi_time.png", dpi=150)


def report(res: dict) -> str:
    e = lambda x: f"{x:.1e}"                                                        # noqa: E731
    L = ["# QHKC-sim v3, этап C4: таблицы прогона", "", f"Коммит `{res['commit']}`, {res['seconds']:.0f} с.", "", "## Предсказания", ""]
    L += common.verdict_table(res["config"]["predictions"], res["verdict"])
    L += ["", "## Сертификат для любого числа слотов", "", "| Стратегия Алисы на отрезке | регистр | невязка Tr_A T = Λ Tr_A | Λ против бездействия |", "|---|---|---|---|"]
    L += [f"| {x['strategy']} | {'да' if x['register'] else 'нет'} | {e(x['residual'])} | {e(x['bob_map_vs_idle'])} |" for x in res["certificate"]]
    L += ["", "Со связью A–B: " + ", ".join(f"J = {float(j):g} → {e(v)}" for j, v in res["coupling_residual"].items()) + ".",
          "", "## Процесс-тензор Боба: Алиса действует против «ничего не делает»", "", "| K | J | перевороты на каждом отрезке | смешанная стратегия |", "|---|---|---|---|"]
    cell = lambda v: e(v["trace_distance"]) if "trace_distance" in v else f"{e(v['hilbert_schmidt'])} (норма Г.–Ш.)"      # noqa: E731
    L += [f"| {p['K']} | {p['J']:g} | {cell(p['repeated flips'])} | {cell(p['mixed'])} |" for p in sorted(res["process"], key=lambda p: (p["J"], p["K"]))]
    L += ["", "Против SWAP-построения `qhkc_sim`: " + ", ".join(f"K = {p['K']}: {e(p['vs_swap_construction'])}" for p in res["process"] if "vs_swap_construction" in p) + ".",
          "", "## Длинные последовательности вмешательств Боба", "", "| K | последовательностей | max различие | разброс выходов |", "|---|---|---|---|"]
    L += [f"| {s['K']} | {s['sequences']} | {e(s['max_difference'])} | {s['output_spread']:.2f} |" for s in res["sequences"]]
    L += ["", "## Контроль: сигнал только в чётности K выходов", "", "| Сколько моментов смотреть вместе | наибольшее расстояние |", "|---|---|"]
    L += [f"| {k} | {v:.2g} |" for k, v in res["parity"]["by_number_of_times"].items()]
    L += ["", "## Представление памяти: расстояние до точного процесса и память, бит", "", "| K | " + " | ".join(f"n = {n}" for n in range(1, 7)) + " |", "|" + "---|" * 7]
    for m in res["memory"]:
        L.append(f"| {m['K']} | " + " | ".join(f"{e(m['distance_to_exact'][n])} / {m['memory_bits'][n]:.4f}" if n in m["distance_to_exact"] else "" for n in range(1, 7)) + " |")
    k = res["coarse_memory"]
    L += ["", "## Одна эффективная мода вместо двух (измерение, без критерия)", "",
          f"Ошибка одномоментной амплитуды {k['max_error_one_time_amplitude']:.3f}; расстояние процессов: "
          + ", ".join(f"K = {n}: {v:.3f}" for n, v in k["process_distance"].items()) + "."]
    return "\n".join(L + ["", "![multi-time](multi_time.png)", ""])


if __name__ == "__main__":
    common.study_main(__doc__, run, report, figures)
