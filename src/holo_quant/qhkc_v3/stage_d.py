"""Stage D of the v3 validation: de Broglie-Bohm theory of the EPR-Bohm experiment.

    PYTHONPATH=src python -m holo_quant.qhkc_v3.stage_d --config configs/qhkc_sim_v3_stage_d.json --out DIR

The nonlocal guidance law is category 3 (classified before the implementation, docs/qhkc_sim_v3/PHYSICS_MODEL_AUDIT.md). A signal out of
quantum equilibrium is a theorem about this law, i.e. a control, not a finding. What is tested: whether the model is solved correctly,
whether equilibrium hides the nonlocality of the individual trajectories, which term carries the signal, how large it is.

Closed forms (Alice's packets separate before Bob's magnet acts; x_B: Bob's initial coordinate along b in units of sigma0): trajectories on
a line do not cross, so quantiles are conserved and   B = +1  iff  Phi(x_B) > 1 - P(+|A's outcome)  (``bob_probability``).
"""
from __future__ import annotations

from . import check_seed, common                       # common first: limits BLAS threads

import math
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
from scipy.stats import binomtest, kstest, norm

from ..qhkc_ref.bohm_grid import pauli_grid
from ..qhkc_sim.models.bohm import NO_MAGNET, Magnet, SternGerlachPair, ensemble

STATES = {"singlet": np.array([0, 1, -1, 0]) / math.sqrt(2),
          "partial": np.array([math.cos(math.pi / 8), 0, 0, math.sin(math.pi / 8)]),
          "product": np.array([1, 1, 0, 0]) / math.sqrt(2)}


def magnets(c, option, order: str):
    """Alice's option [theta, phi] in degrees or null (no magnet); order: 'A first', 'together', 'B first'."""
    ta, tb = {"A first": (0.0, c["gap"]), "together": (0.0, 0.0), "B first": (c["gap"], 0.0)}[order]
    kw = dict(duration=c["duration"], kick=c["kick"])
    a = NO_MAGNET if option is None else Magnet(*np.radians(option), start=ta, **kw)
    return a, Magnet(*np.radians(c["bob"]), start=tb, **kw)


def name(option) -> str:
    return "none" if option is None else f"{option[0]:g}/{option[1]:g}"


def trajectories(m: SternGerlachPair, r0, c, **kw) -> dict:
    return m.run(r0, c["t_end"], c["dt_spin" if m.law == "spin_current" else "dt"], **kw)


def pair(c, state, option, order, law="convective") -> SternGerlachPair:
    return SternGerlachPair(STATES[state], *magnets(c, option, order), law=law)


# ====================================================================== closed forms (Alice first)
def alice_law(m: SternGerlachPair):
    """P(A = +), P(B = + | A = +), P(B = + | A = -)."""
    p = np.abs(m.c) ** 2
    pa = p.sum(1)
    return pa[0], p[0, 0] / pa[0] if pa[0] else 0.0, p[1, 0] / pa[1] if pa[1] else 0.0


def bob_probability(m: SternGerlachPair, shift_a=(0, 0, 0), shift_b=(0, 0, 0), scale=1.0) -> float:
    """P(B = +) for a displaced / rescaled Gaussian ensemble of initial positions."""
    up = lambda p, mean: norm.sf((norm.isf(p) - mean) / scale)                       # noqa: E731
    mean_b = float(m.bob.frame()[2] @ shift_b)
    if m.alice.kick == 0:
        return float(up((np.abs(m.c) ** 2).sum(0)[0], mean_b))
    pa, bp, bm = alice_law(m)
    qa = up(pa, float(m.alice.frame()[2] @ shift_a))
    return float(qa * up(bp, mean_b) + (1 - qa) * up(bm, mean_b))


def flip_probability(m1: SternGerlachPair, m2: SternGerlachPair) -> float:
    """Singlet, equilibrium: probability that the SAME pair gives Bob another outcome when Alice's axis is changed."""
    a1, a2 = m1.alice.frame()[2], m2.alice.frame()[2]
    same = 1 - math.acos(np.clip(a1 @ a2, -1, 1)) / math.pi
    (_, p1, q1), (_, p2, q2) = alice_law(m1), alice_law(m2)
    return 0.5 * same * (abs(p1 - p2) + abs(q1 - q2)) + 0.5 * (1 - same) * (abs(p1 - q2) + abs(q1 - p2))


def information(p: list[float]) -> float:
    """Bits about a fair choice between two of Alice's options carried by one outcome of Bob."""
    h = lambda q: -sum(x * math.log2(x) for x in (q, 1 - q) if x > 0)                # noqa: E731
    return h(sum(p) / 2) - (h(p[0]) + h(p[1])) / 2


# ====================================================================== tasks
def grid_task(args):
    c, label, seed = args
    rng = np.random.default_rng(seed)
    g = c["grid"]
    if label == "singlet, together":
        m = pair(c, "singlet", c["alice"][2], "together")
    else:
        chi = rng.normal(size=4) + 1j * rng.normal(size=4)
        a, b = magnets(dict(c, gap=g["gap"]), c["alice"][-1], "A first")
        m = SternGerlachPair(chi / np.linalg.norm(chi), a, b)
    x0 = m.to_frames(ensemble(g["particles"], rng))[:, :, 2]
    force = lambda s: (lambda t: s.kick / s.duration if s.start <= t < s.start + s.duration else 0.0)       # noqa: E731
    r = pauli_grid(m.chi, m.alice.frame()[2], m.bob.frame()[2], force(m.alice), force(m.bob), g["t_end"], n=g["n"], dt=g["dt"],
                   half_width=g["half_width"], particles=x0)
    qa, qb = np.meshgrid(r["q"], r["q"], indexing="ij")
    full = np.zeros((len(x0), 2, 3))
    full[:, :, 2] = x0
    lab = np.stack([full[:, 0] @ m.alice.frame(), full[:, 1] @ m.bob.frame()], 1)
    d = np.abs(m.run(lab, g["t_end"], c["dt"])["x"][:, :, 2] * m.width(g["t_end"]) - r["particles"]).max(1)
    return {"case": label, "norm": abs(r["norm"] - 1), "density": float(np.abs(r["rho"] - m.density(qa, qb, g["t_end"])).max() / r["rho"].max()),
            "trajectory_median": float(np.median(d)), "trajectory_99": float(np.quantile(d, 0.99)), "trajectory_max": float(d.max())}


def series_task(args):
    """One ensemble of initial positions, all options of Alice (the same pairs for every option)."""
    c, spec, seed = args
    rng = np.random.default_rng(seed)
    r0 = ensemble(spec["n"], rng, spec.get("shift_a", (0, 0, 0)), spec.get("shift_b", (0, 0, 0)), spec.get("scale", 1.0))
    equilibrium = not any(k in spec for k in ("shift_a", "shift_b", "scale"))
    t_end = c["t_end"]
    rows, bob, far = [], {}, {}
    for option in c["alice"]:
        m = pair(c, spec["state"], option, spec["order"], spec.get("law", "convective"))
        r = trajectories(m, r0, c)
        o = r["outcomes"]
        p = np.abs(m.c) ** 2
        w = m.width(t_end)
        bob[name(option)], far[name(option)] = o[:, 1], r["x"][:, 1, 2]
        row = {"alice": name(option), "p_bob": float(np.mean(o[:, 1] > 0)), "p_bob_qm": float(p.sum(0)[0]), "x_bob_mean": float(r["x"][:, 1, 2].mean())}
        if option is not None:
            e = float(o.prod(1).mean())
            row.update(E=e, E_qm=float(p[0, 0] + p[1, 1] - p[0, 1] - p[1, 0]))
        if spec["order"] == "A first" and spec.get("law", "convective") == "convective":
            x0, (pa, bp, bm) = m.to_frames(r0)[:, :, 2], alice_law(m)
            if option is None:
                rule = np.where(norm.cdf(x0[:, 1]) > 1 - p.sum(0)[0], 1, -1)
            else:
                rule = np.where(norm.cdf(x0[:, 1]) > 1 - np.where(norm.cdf(x0[:, 0]) > 1 - pa, bp, bm), 1, -1)
            row["pairs_off_the_rule"] = int(np.sum(rule != o[:, 1]))
            row["p_bob_closed_form"] = bob_probability(m, spec.get("shift_a", (0, 0, 0)), spec.get("shift_b", (0, 0, 0)), spec.get("scale", 1.0))
        if equilibrium:
            for k, side in enumerate(("A", "B")):
                d, q = (m.alice, m.bob)[k].motion(t_end)[1] / w, p.sum(1 - k)
                row["ks_" + side] = float(kstest(r["x"][:, k, 2], lambda x: q[0] * norm.cdf(x - d) + q[1] * norm.cdf(x + d)).pvalue)
        rows.append(row)
    pairs = []
    for i, j in combinations(range(len(c["alice"])), 2):
        a, b = c["alice"][i], c["alice"][j]
        up, down = int(np.sum((bob[name(a)] < 0) & (bob[name(b)] > 0))), int(np.sum((bob[name(a)] > 0) & (bob[name(b)] < 0)))
        q = {"options": [name(a), name(b)], "minus_to_plus": up, "plus_to_minus": down,
             "p": float(binomtest(up, up + down).pvalue) if up + down else 1.0, "max_shift_of_x_bob": float(np.abs(far[name(a)] - far[name(b)]).max())}
        if a is not None and spec["state"] == "singlet" and spec["order"] == "A first" and equilibrium and spec.get("law", "convective") == "convective":
            q["flip_closed_form"] = flip_probability(pair(c, "singlet", a, "A first"), pair(c, "singlet", b, "A first"))
        pairs.append(q)
    return {**spec, "options": rows, "pairs": pairs, "equilibrium": equilibrium}


def law_task(args):
    """The same pairs under the two guidance laws: how many individual outcomes differ."""
    c, shift, n, seed = args
    r0 = ensemble(n, np.random.default_rng(seed), shift_b=shift)
    out = []
    for option in c["alice"]:
        o = [trajectories(pair(c, "singlet", option, "A first", law), r0, c)["outcomes"] for law in ("convective", "spin_current")]
        out.append({"alice": name(option), "p_bob": [float(np.mean(x[:, 1] > 0)) for x in o], "different_outcomes": float(np.mean((o[0] != o[1])[:, int(option is None):].any(1))),
                    "bob_minus_to_plus": int(np.sum((o[0][:, 1] < 0) & (o[1][:, 1] > 0))), "bob_plus_to_minus": int(np.sum((o[0][:, 1] > 0) & (o[1][:, 1] < 0)))})
    return {"shift_b": list(shift), "n": n, "options": out}


def chsh_task(args):
    c, law, n, seed = args
    rng, s, var = np.random.default_rng(seed), 0.0, 0.0
    for (a, b), sign in zip(((0, 45), (0, -45), (90, 45), (90, -45)), (-1, -1, -1, 1)):
        ca = dict(c, bob=[b, 0])
        e = float(trajectories(pair(ca, "singlet", [a, 0], "together", law), ensemble(n, rng), c)["outcomes"].prod(1).mean())
        s, var = s + sign * e, var + (1 - e * e) / n
    return {"law": law, "n": 4 * n, "S": s, "sigma": math.sqrt(var)}


def relax_task(args):
    """Valentini & Westman (2005): a particle in a square box of side pi, 16 modes with random phases, rho_0 = |ground state|^2."""
    c, phase_seed, start, seed, step_factor = args
    phase = np.exp(2j * math.pi * np.random.default_rng(phase_seed).random((4, 4)))
    k = np.arange(1, 5)
    energy = (k[:, None] ** 2 + k[None] ** 2) / 2
    rng = np.random.default_rng(seed)
    amp = lambda t: phase * np.exp(-1j * energy * t) / 4 * (2 / math.pi)              # noqa: E731

    def psi2(x, y, t):
        return np.abs(((np.sin(x[:, None] * k) @ amp(t)) * np.sin(y[:, None] * k)).sum(1)) ** 2

    def draw(n):                                                                      # rejection sampling
        got = []
        bound = 4 / math.pi ** 2 * (16 if start == "equilibrium" else 1)
        while sum(len(g) for g in got) < n:
            z = rng.random((400000, 2)) * math.pi
            f = psi2(z[:, 0], z[:, 1], 0.0) if start == "equilibrium" else 4 / math.pi ** 2 * np.prod(np.sin(z) ** 2, axis=1)
            got.append(z[rng.random(len(z)) * bound < f])
        return np.concatenate(got)[:n].T

    def velocity(z, t):
        ax, ay = z[0][:, None] * k, z[1][:, None] * k
        sx, sy, a = np.sin(ax), np.sin(ay), amp(t)
        m = sx @ a
        p = (m * sy).sum(1)
        return np.stack([(((np.cos(ax) * k) @ a * sy).sum(1) / p).imag, ((m * np.cos(ay) * k).sum(1) / p).imag])

    cells, n = c["cells"], c["particles"]
    edge = np.linspace(0, math.pi, cells + 1)

    def h_bar(z, t):
        fine = (edge[:-1, None] + (np.arange(6) + 0.5) / 6 * edge[1]).ravel()
        s = np.sin(fine[:, None] * k)
        eq = (np.abs(s @ amp(t) @ s.T) ** 2).reshape(cells, 6, cells, 6).sum((1, 3))
        eq /= eq.sum()
        r = np.histogram2d(z[0], z[1], bins=(edge, edge))[0]
        inside = r.sum()
        r /= inside
        ok = r > 0
        return float((r[ok] * np.log(r[ok] / eq[ok])).sum() - (ok.sum() - 1) / (2 * inside)), int(n - inside)

    z, dt = draw(n), math.pi / 4 / c["steps"] / step_factor
    series, out = [], 0
    for i in range(9):
        t0 = i * math.pi / 4
        h, out = h_bar(z, t0)
        series.append(h)
        if i == 8:
            break
        for j in range(c["steps"] * step_factor):
            t = t0 + j * dt
            k1 = velocity(z, t)
            k2 = velocity(z + dt / 2 * k1, t + dt / 2)
            k3 = velocity(z + dt / 2 * k2, t + dt / 2)
            z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + velocity(z + dt * k3, t + dt))
    times = [i * math.pi / 4 for i in range(9)]
    tc = float(-1 / np.polyfit(times, np.log(np.clip(series, 1e-6, None)), 1)[0]) if start != "equilibrium" else None
    return {"phases": phase_seed, "start": start, "step_factor": step_factor, "times": times, "H": series, "time_constant": tc, "lost": out}


# ====================================================================== study
def run(cfg: dict):
    c, s0 = cfg, check_seed(cfg["seeds"]["bohm"])
    b = Magnet(*np.radians(c["bob"])).frame()[2]
    vec = lambda x: (x * b).tolist()                                                  # noqa: E731
    n, ns = c["n"], c["n_spin"]
    eq = [dict(state=s, order=o, n=n) for s in ("singlet", "partial") for o in ("A first", "together", "B first")]
    eq += [dict(state="singlet", order=o, law="spin_current", n=ns) for o in ("A first", "together")]
    non = [dict(state="singlet", order="A first", n=n, shift_b=vec(d)) for d in c["shifts"]]
    non += [dict(state="singlet", order="A first", n=n, shift_a=vec(c["main_shift"])), dict(state="singlet", order="A first", n=n, scale=0.5),
            dict(state="partial", order="A first", n=n, shift_b=vec(c["main_shift"])), dict(state="singlet", order="together", n=n, shift_b=vec(c["main_shift"]))]
    cut = [dict(state="singlet", order="B first", n=n, shift_b=vec(c["main_shift"])), dict(state="singlet", order="A first", law="local", n=n, shift_b=vec(c["main_shift"])),
           dict(state="product", order="A first", n=n, shift_b=vec(c["main_shift"])), dict(state="singlet", order="A first", law="local", n=n)]
    jobs = [(series_task, (c, spec, [s0, i])) for i, spec in enumerate(eq + non + cut)]
    jobs += [(law_task, (c, vec(x), ns, [s0, 50 + i])) for i, x in enumerate((0.0, c["main_shift"]))]
    jobs += [(chsh_task, (c, "convective", c["n_chsh"], [s0, 60])), (chsh_task, (c, "local", c["n_chsh"], [s0, 61]))]
    jobs += [(grid_task, (c, x, [s0, 70 + i])) for i, x in enumerate(("singlet, together", "random state, A first"))]
    r = c["relaxation"]
    s1 = check_seed(cfg["seeds"]["relaxation"])
    jobs += [(relax_task, (r, [s1, i], "ground state", [s1, 100 + i], 1)) for i in range(r["phase_sets"])]
    jobs += [(relax_task, (r, [s1, 0], "equilibrium", [s1, 200], 1)), (relax_task, (r, [s1, 0], "ground state", [s1, 100], 2))]
    with ProcessPoolExecutor(c["workers"]) as ex:
        out = [f.result() for f in [ex.submit(f, a) for f, a in sorted(jobs, key=lambda j: j[0] is not grid_task)]]
    k = [f for f, _ in sorted(jobs, key=lambda j: j[0] is not grid_task)]
    get = lambda f: [o for g, o in zip(k, out) if g is f]                             # noqa: E731
    series = get(series_task)
    e, x, a = series[:len(eq)], series[len(eq):len(eq) + len(non)], series[len(eq) + len(non):]
    grid, laws, ch, rel = get(grid_task), get(law_task), get(chsh_task), get(relax_task)
    z = lambda f, p, m: abs(f - p) / math.sqrt(max(p * (1 - p), 1e-12) / m)           # noqa: E731
    ze = lambda v, q, m: abs(v - q) / math.sqrt(max(1 - q * q, 1e-9) / m)             # noqa: E731
    ks = [o[s] for t in e for o in t["options"] for s in ("ks_A", "ks_B")]
    mc = [q["p"] for t in e for q in t["pairs"]]
    zq = max(ze(o["E"], o["E_qm"], t["n"]) for t in e for o in t["options"] if "E" in o)
    zb = max(z(o["p_bob"], o["p_bob_qm"], t["n"]) for t in e for o in t["options"])
    flips = [(q["minus_to_plus"] + q["plus_to_minus"], q["flip_closed_form"], t["n"]) for t in e for q in t["pairs"] if "flip_closed_form" in q]
    zf = max(z(f / m, p, m) if 0 < p < 1 else (0.0 if f == p * m else math.inf) for f, p, m in flips)
    zn = max(z(o["p_bob"], o["p_bob_closed_form"], t["n"]) for t in e + x for o in t["options"] if "p_bob_closed_form" in o)
    spread = lambda t: max(o["p_bob"] for o in t["options"]) - min(o["p_bob"] for o in t["options"])       # noqa: E731
    shifted = [t for t in x if "shift_b" in t and t["state"] == "singlet" and t["order"] == "A first"]
    off = max(o["pairs_off_the_rule"] / t["n"] for t in e + x for o in t["options"] if "pairs_off_the_rule" in o)
    sym = next(t for t in x if "scale" in t)
    silent = lambda t: all(q["minus_to_plus"] == q["plus_to_minus"] == 0 for q in t["pairs"])              # noqa: E731
    ground = [t for t in rel if t["start"] == "ground state" and t["step_factor"] == 1]
    tc = float(np.mean([t["time_constant"] for t in ground]))
    noise = r["cells"] ** 2 / (2 * r["particles"])
    summary = {"smallest_ks_p_times_tests": min(ks) * len(ks), "smallest_mcnemar_p_times_tests": min(mc) * len(mc), "tests": [len(ks), len(mc)], "largest_fraction_off_the_rule": off,
               "largest_z": {"E against QM": zq, "P(B=+) against QM": zb, "flip fraction against closed form": zf, "P(B=+) against closed form": zn},
               "information_bits": [{"shift": d, "bits_none_vs_parallel": information([o["p_bob_closed_form"] for o in t["options"][:2]])} for d, t in zip(c["shifts"], shifted)],
               "mean_time_constant": tc, "published_time_constant": 4.0, "sampling_bias_of_H": noise}
    verdict = {
        "B1": all(g["density"] <= 1e-5 and g["trajectory_median"] <= 1e-3 and g["trajectory_99"] <= 0.02 for g in grid),
        "B2": min(ks) * len(ks) > 0.01,
        "B3": zq < 4.5 and zb < 4.5 and abs(ch[0]["S"] - 2 * math.sqrt(2)) < 4 * ch[0]["sigma"],
        "B4": min(mc) * len(mc) > 0.01 and off <= 1e-4 and zf < 4.5 and max(p for _, p, _ in flips) > 0.1,
        "B5": zn < 4.5 and all(spread(t) > 10 * 0.5 / math.sqrt(t["n"]) for d, t in zip(c["shifts"], shifted) if d >= 0.25)
        and min(q["p"] for q in sym["pairs"]) * len(sym["pairs"]) > 0.01,
        "B6": all(silent(t) for t in a) and abs(ch[1]["S"]) < 2 + 4 * ch[1]["sigma"],
        "B7": max(o["different_outcomes"] for t in laws for o in t["options"]) > 0.01,
        "B8": all(t["H"][-1] < 0.5 * t["H"][0] for t in ground) and 2 <= tc <= 8 and max(abs(h) for t in rel if t["start"] == "equilibrium" for h in t["H"]) < noise}
    return {"grid": grid, "equilibrium": e, "nonequilibrium": x, "channel_cut": a, "laws": laws, "chsh": ch, "relaxation": rel, "summary": summary,
            "verdict": {k: bool(v) for k, v in verdict.items()}}, {}


def figures(res, arrays, out) -> None:
    c = res["config"]
    fig, (a, b, d) = common.axes(3, 4.7)
    m = pair(c, "singlet", [45, 0], "A first")
    q0 = np.linspace(-1.8, 1.8, 13)
    b_axis = m.bob.frame()[2]
    t = np.linspace(0, 12, 121)
    for i, (opt, lab) in enumerate(((None, "Alice: no magnet"), (c["alice"][1], "Alice: magnet parallel to Bob's"))):
        r0 = np.zeros((len(q0), 2, 3))
        r0[:, 1] = q0[:, None] * b_axis
        r0[:, 0] = 0.8 * b_axis
        mm = pair(c, "singlet", opt, "A first")
        snap = mm.run(r0, 12.0, 0.02, snapshots=t)["snapshots"]
        y = np.array([snap[float(s)][:, 1, 2] * mm.width(s) for s in t])
        for j in range(len(q0)):
            a.plot(t, y[:, j], color=common.COLORS[i], lw=1.1, label=lab if j == 0 else None, ls=("-", "--")[i])
    a.set(xlabel="time", ylabel="position of Bob's particle", title="Same pairs, different Alice")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    sh = [0.0, *c["shifts"]]
    main = [next(x for x in res["equilibrium"] if x["state"] == "singlet" and x["order"] == "A first")] + \
           [x for x in res["nonequilibrium"] if "shift_b" in x and x["state"] == "singlet" and x["order"] == "A first"]
    grid = np.linspace(0, max(sh), 50)
    for i, k in enumerate((1, 2, 3)):
        mm = pair(c, "singlet", c["alice"][k], "A first")
        b.plot(grid, [bob_probability(mm, shift_b=x * b_axis) for x in grid], color=common.COLORS[i], lw=1.5)
        b.plot(sh, [x["options"][k]["p_bob"] for x in main], common.MARKERS[i], color=common.COLORS[i], label="Alice: " + name(c["alice"][k]) + (" or no magnet" if k == 3 else ""))
    b.set(xlabel="displacement from equilibrium, units of packet width", ylabel="P(B = +1)", title="Signal needs nonequilibrium")
    b.legend(frameon=False, fontsize=8)
    shown = [r for r in res["relaxation"] if r["step_factor"] == 1]
    for i, r in enumerate(shown):
        d.semilogy(r["times"], np.clip(r["H"], 1e-4, None), common.MARKERS[i] + "-", color=common.COLORS[i], lw=1.5, label=f"{r['start']}" + (f", phases {i + 1}" if r["start"] != "equilibrium" else ""))
    d.set(xlabel="time", ylabel="coarse-grained H", title="Relaxation to equilibrium (16 modes)")
    d.legend(frameon=False, fontsize=8)
    fig.savefig(out / "bohm.png", dpi=150)


def report(res: dict) -> str:
    c, s = res["config"], res["summary"]
    L = ["# QHKC-sim v3, этап D: модель де Бройля–Бома (таблицы прогона)", "", f"Коммит `{res['commit']}`, {res['seconds']:.0f} с.", "",
         "Уравнение ведения нелокально по определению теории (категория 3). Сигнал вне равновесия — контроль, а не находка.", "", "## Предсказания", ""]
    L += common.verdict_table(c["predictions"], res["verdict"])
    L += ["", "## Независимое решение на сетке", "", "| Случай | норма | плотность | траектории: медиана | 99 % | max |", "|---|---|---|---|---|---|"]
    L += [f"| {g['case']} | {g['norm']:.1e} | {g['density']:.1e} | {g['trajectory_median']:.1e} | {g['trajectory_99']:.1e} | {g['trajectory_max']:.1e} |" for g in res["grid"]]
    title = lambda t: f"{t['state']}, {t['order']}, {t.get('law', 'convective')}"      # noqa: E731
    L += ["", "## Равновесие", "", "| Состояние, порядок, закон | Алиса | E | E (КМ) | P(B=+) | P(B=+) (КМ) | KS A | KS B |", "|" + "---|" * 8]
    for t in res["equilibrium"]:
        L += [f"| {title(t)} | {o['alice']} | " + (f"{o['E']:+.4f} | {o['E_qm']:+.4f}" if "E" in o else " | ") + f" | {o['p_bob']:.4f} | {o['p_bob_qm']:.4f} | {o['ks_A']:.2f} | {o['ks_B']:.2f} |" for o in t["options"]]
    L += ["", f"Наименьшее p × число тестов: распределения {s['smallest_ks_p_times_tests']:.2f} (из {s['tests'][0]}), Боб при разных Алисах {s['smallest_mcnemar_p_times_tests']:.2f} (из {s['tests'][1]}).",
          "Наибольшие отклонения в σ: " + ", ".join(f"{k} {v:.2f}" for k, v in s["largest_z"].items()) + ".",
          "CHSH: " + ", ".join(f"{x['law']} {x['S']:.4f} ± {x['sigma']:.4f}" for x in res["chsh"]) + ".",
          "", "Те же пары, другая ось Алисы (синглет, Алиса первой): сколько исходов Боба меняется", "", "| Алиса | − → + | + → − | доля | формула |", "|---|---|---|---|---|"]
    first = res["equilibrium"][0]
    L += [f"| {q['options'][0]} → {q['options'][1]} | {q['minus_to_plus']} | {q['plus_to_minus']} | {(q['minus_to_plus'] + q['plus_to_minus']) / first['n']:.4f} | "
          + (f"{q['flip_closed_form']:.4f}" if "flip_closed_form" in q else "") + " |" for q in first["pairs"]]
    opts = [name(o) for o in c["alice"]]
    dev = lambda t: ", ".join([f"сдвиг {k[-1].upper()} {np.linalg.norm(t[k]):.2f}" for k in ("shift_a", "shift_b") if k in t] + ([f"ширина × {t['scale']}"] if "scale" in t else [])) or "равновесие"     # noqa: E731
    L += ["", "## Неравновесие: P(B=+) при разных действиях Алисы", "", "Во второй строке ячейки — формула.", "", "| Ансамбль | " + " | ".join(opts) + " |", "|" + "---|" * (len(opts) + 1)]
    for t in res["nonequilibrium"]:
        L.append(f"| {title(t)}; {dev(t)} | " + " | ".join(f"{o['p_bob']:.4f}" + (f"<br>{o['p_bob_closed_form']:.4f}" if "p_bob_closed_form" in o else "") for o in t["options"]) + " |")
    L += ["", "Информация одного исхода Боба о выборе Алисы «нет магнита / вдоль оси Боба»: " + ", ".join(f"сдвиг {x['shift']:g} → {x['bits_none_vs_parallel']:.4f} бит" for x in s["information_bits"]) + "."]
    L += ["", "## Канал отключён", "", "| Случай | изменившихся исходов Боба (все пары вариантов) | наибольший сдвиг x_B |", "|---|---|---|"]
    L += [f"| {title(t)}; {dev(t)} | {sum(q['minus_to_plus'] + q['plus_to_minus'] for q in t['pairs'])} | {max(q['max_shift_of_x_bob'] for q in t['pairs']):.1e} |" for t in res["channel_cut"]]
    L += ["", "## Два закона ведения на одних и тех же парах", "", "| Ансамбль | Алиса | P(B=+) обычный | P(B=+) со спиновым током | пар с другим исходом | у Боба − → + | + → − |", "|" + "---|" * 7]
    L += [f"| сдвиг B {np.linalg.norm(t['shift_b']):.2f} | {o['alice']} | {o['p_bob'][0]:.4f} | {o['p_bob'][1]:.4f} | {o['different_outcomes']:.4f} | {o['bob_minus_to_plus']} | {o['bob_plus_to_minus']} |" for t in res["laws"] for o in t["options"]]
    L += ["", "## Релаксация (16 мод в ящике)", "", "| Начало | фазы | шаг | H по времени 0…2π | постоянная времени | вышло за стенки |", "|---|---|---|---|---|---|"]
    L += [f"| {t['start']} | {t['phases'][1]} | 1/{t['step_factor']} | " + ", ".join(f"{h:.3f}" for h in t["H"]) + f" | {t['time_constant'] if t['time_constant'] is None else round(t['time_constant'], 2)} | {t['lost']} |" for t in res["relaxation"]]
    L += ["", f"Средняя постоянная времени {s['mean_time_constant']:.2f}; опубликовано ≈ 4 (Valentini, Westman 2005, другие фазы). Уровень шума выборки {s['sampling_bias_of_H']:.4f}."]
    return "\n".join(L + ["", "![de Broglie-Bohm](bohm.png)", ""])


if __name__ == "__main__":
    common.study_main(__doc__, run, report, figures)
