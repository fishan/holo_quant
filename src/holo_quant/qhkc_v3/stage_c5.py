"""Stage C5 of the v3 validation: numerical approximations, scaling and spurious effects.

    PYTHONPATH=src python -m holo_quant.qhkc_v3.stage_c5 --config configs/qhkc_sim_v3_stage_c5.json --out DIR
"""
from __future__ import annotations

from . import check_seed, common                       # common first: limits BLAS threads

import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..qhkc_sim import channels as ch
from ..qhkc_sim.correlations import trace_distance
from ..qhkc_sim.dynamics import Hamiltonian, Lindbladian, unitary_propagator
from ..qhkc_sim.evolution import Scenario, run as simulate
from ..qhkc_sim.interaction import Protocol, Pulse
from ..qhkc_sim.operators import SIGMA_MINUS, X, Y, Z, destroy, number, rotation
from ..qhkc_sim.space import Space
from ..qhkc_sim.state import DensityMatrix, StateVector
from ..qhkc_sim.states import partially_entangled

AB = Space.qubits("A", "B")
maxabs = lambda a, b: float(np.abs(np.asarray(a) - np.asarray(b)).max())             # noqa: E731


def two_qubits() -> Lindbladian:
    h = Hamiltonian(AB, [(0.8, X, "A"), (0.5, Z, "A"), (0.7, Z, "B"), (0.4, Y, "B"), (0.3, np.kron(X, X), ("A", "B"))])
    return Lindbladian(h, [(0.05, SIGMA_MINUS, "A"), (0.03, Z, "B")])


# ---------------------------------------------------------------------- N1, N2
def step_convergence(c) -> dict:
    space = Space.qubits("A")
    rho = DensityMatrix.pure([0.6, 0.8], space)
    out = {}
    for shape in ("cosine", "gaussian"):
        p = Pulse(5.0, 0.3, 1.4, "x", shape, detuning=2.0)
        lind = Lindbladian(Hamiltonian(space, [(0.5, Y, "A")] + p.terms("A")), [(0.2, SIGMA_MINUS, "A")])
        knots = [0.0, 0.3, 1.7, 2.0]                         # the reference integrates each smooth piece separately
        ref = lind.evolve(rho, knots[:2], method="ode", rtol=1e-13, atol=1e-15)[-1]
        for a, b in zip(knots[1:-1], knots[2:]):
            ref = lind.evolve(ref, [a, b], method="ode", rtol=1e-13, atol=1e-15, max_step=0.01)[-1]
        err = [maxabs(lind.evolve(rho, [0.0, 2.0], max_step=h)[-1].matrix, ref.matrix) for h in c["steps"]]
        s = np.log2(np.array(err[:-1]) / np.array(err[1:]))
        out[shape] = {"step": c["steps"], "error": err, "orders": s.tolist()}
    return out


def mp_reference(lind, rho, t, digits) -> np.ndarray:
    import mpmath as mp

    with mp.workdps(digits):
        g = mp.matrix([[mp.mpc(z.real, z.imag) for z in row] for row in lind.generator() * 1.0]) * mp.mpf(t)
        n = 12
        g = g / 2 ** n                                       # scaling and squaring with a Taylor series
        e, term = mp.eye(g.rows), mp.eye(g.rows)
        for k in range(1, 22):
            term = term * g / k
            e = e + term
        for _ in range(n):
            e = e * e
        v = e * mp.matrix([mp.mpc(z.real, z.imag) for z in rho.reshape(-1)])
        return np.array([complex(x) for x in v]).reshape(rho.shape)


def integrators(c) -> dict:
    import qutip as qt

    lind, rho, t = two_qubits(), partially_entangled(0.5), c["integrator_time"]
    ref = mp_reference(lind, rho.matrix, t, c["digits"])
    out = {"expm": maxabs(lind.evolve(rho, [0, t])[-1].matrix, ref), "krylov": maxabs(lind.evolve(rho, [0, t], method="krylov")[-1].matrix, ref)}
    out["dop853"] = {str(r): maxabs(lind.evolve(rho, [0, t], method="ode", rtol=r, atol=r * 1e-2)[-1].matrix, ref) for r in c["rtols"]}
    h = qt.Qobj(lind.hamiltonian.matrix(), dims=[[2, 2]] * 2)
    jumps = [math.sqrt(g) * qt.Qobj(m, dims=[[2, 2]] * 2) for g, m in lind.jumps(0)]
    r = qt.mesolve(h, qt.Qobj(rho.matrix, dims=[[2, 2]] * 2), [0, t], jumps, options={"atol": 1e-12, "rtol": 1e-10, "nsteps": 10 ** 6})
    return {**out, "qutip": maxabs(r.states[-1].full(), ref)}


def trajectories(c) -> dict:
    from ..qhkc_ref import scenarios as sc
    from ..qhkc_ref.engine_trajectories import TrajectoryEngine

    lind, rho = two_qubits(), partially_entangled(0.5)
    exact = lind.evolve(rho, [0, 5.0])[-1].matrix
    s = sc.make("c5", "traj", [("A", 2), ("B", 2)], rho.matrix, [0.0, 5.0],
                hamiltonian=[sc.term(lind.hamiltonian.matrix(), ["A", "B"], 1.0)], dissipators=[sc.term(m, ["A", "B"], g) for g, m in lind.jumps(0)])
    return {str(n): float(np.linalg.norm(TrajectoryEngine(s, n, check_seed(c["seeds"]["trajectories"])).estimate([["A", "B"]])["states"][-1]["A,B"]["mean"] - exact))
            for n in c["trajectories"]}


# ---------------------------------------------------------------------- N3, N4
def truncation(job) -> dict:
    c, m = job
    k = c["truncation"]
    t = list(np.linspace(0, k["t_end"], k["n_t"]))

    def bob(n):
        a = destroy(n)
        space = Space([("B", 2), ("M", n + 1)])
        h = Hamiltonian(space, [(-0.5, Z, "B"), (1.0, number(n), "M"), (k["g"], np.kron(X, a + a.conj().T), ("B", "M"))])
        rho = DensityMatrix(np.kron(np.full((2, 2), 0.5), np.diag(np.eye(n + 1)[m])), space)
        return np.array([x.ptrace("B").matrix for x in Lindbladian(h, [(0.1, a, "M")]).evolve(rho, t, method="ode", rtol=1e-11, atol=1e-13)])

    ref = bob(m + k["reference_extra"])
    return {"photons": m, "error": {str(e): maxabs(bob(m + e), ref) for e in k["extra"]}}


def bath_modes(c) -> dict:
    k = c["bath_modes"]
    t = np.linspace(0, k["t_end"], k["n_t"])
    d = np.sqrt(complex(k["lam"] ** 2 - 2 * k["gamma0"] * k["lam"]))
    exact = np.abs(np.exp(-k["lam"] * t / 2) * (np.cosh(d * t / 2) + k["lam"] / d * np.sinh(d * t / 2))) ** 2
    err = {}
    for m in k["m"]:
        dw = 2 * k["half_width"] / m
        w = -k["half_width"] + (np.arange(m) + 0.5) * dw
        g = np.sqrt(k["gamma0"] * k["lam"] ** 2 / (2 * np.pi * (w ** 2 + k["lam"] ** 2)) * dw)          # Lorentzian J(w) dw
        h = np.zeros((m + 1, m + 1))                             # single-excitation sector: qubit, mode 1..m
        h[0, 1:] = h[1:, 0] = g
        h[np.arange(1, m + 1), np.arange(1, m + 1)] = w
        space = Space([("S", m + 1)])
        u = unitary_propagator(Hamiltonian(space, [(1.0, h, "S")]), 0, t[1])
        v, p = StateVector(np.eye(m + 1)[0], space), [1.0]
        for _ in t[1:]:
            v = StateVector(u @ v.vector, space, atol=1e-9)
            p.append(abs(v.vector[0]) ** 2)
        err[str(m)] = maxabs(p, exact)
    return err


# ---------------------------------------------------------------------- N5, N6, N7
def long_run(c) -> dict:
    n, dt = c["long"]["steps"], c["long"]["dt"]
    out = {}
    marks = sorted({int(x) for x in np.logspace(0, math.log10(n), 25)})
    for name, lind in (("closed", Lindbladian(two_qubits().hamiltonian)), ("open", two_qubits())):
        rho = partially_entangled(0.5)
        p, v = lind.propagator(0, dt), rho.matrix.reshape(-1)
        w, u = np.linalg.eigh(lind.hamiltonian.matrix())
        rows = []
        for i in range(1, n + 1):
            v = p @ v
            if i in marks:
                m = v.reshape(4, 4)
                row = {"step": i, "trace": abs(np.trace(m) - 1), "hermiticity": float(np.abs(m - m.conj().T).max()),
                       "min_eigenvalue": float(np.linalg.eigvalsh(0.5 * (m + m.conj().T)).min())}
                if name == "closed":
                    x = u @ np.diag(np.exp(-1j * w * i * dt)) @ u.conj().T
                    row["error"] = maxabs(m, x @ rho.matrix @ x.conj().T)
                rows.append({k: float(q) for k, q in row.items()})
        out[name] = rows
    return out


def dimension(job) -> dict:
    c, D = job
    rng = np.random.default_rng([check_seed(c["seeds"]["random_generators"]), D])
    g = lambda: rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))              # noqa: E731
    space = Space([("S", D)])
    h = g()
    h = (h + h.conj().T) / np.linalg.norm(h + h.conj().T, 2)
    jumps = [(x := g()) / np.linalg.norm(x, 2) for _ in range(3)]
    lind = Lindbladian(Hamiltonian(space, [(1.0, h, "S")]), [(0.3, x, "S") for x in jumps])
    psi = g()[:, 0]
    rho = DensityMatrix.pure(psi / np.linalg.norm(psi), space)
    t0 = time.perf_counter()
    p = lind.propagator(0, 2.0)
    sec = time.perf_counter() - t0
    ode = lind.evolve(rho, [0, 2.0], method="ode", rtol=1e-12, atol=1e-14)[-1]
    choi = p.reshape(D, D, D, D).transpose(2, 0, 3, 1)
    return {"D": D, "seconds": sec, "expm_vs_ode": maxabs((p @ rho.matrix.reshape(-1)).reshape(D, D), ode.matrix),
            "choi_min": float(np.linalg.eigvalsh(choi.reshape(D * D, D * D)).min()),
            "trace_condition": maxabs(np.einsum("iojo->ij", choi), np.eye(D))}


def representations(job) -> dict:
    c, n = job
    names = [f"Q{i}" for i in range(n)]
    space = Space.qubits(*names)
    gates = [(rotation((1, i % 3, 0.5), 0.3 + 0.1 * i), (q,)) for i, q in enumerate(names)] + [
        (np.diag(np.exp(-1j * 0.4 * np.array([1, -1, -1, 1]))), (a, b)) for a, b in zip(names[:-1], names[1:])]
    v = StateVector(np.eye(space.dim)[0], space, atol=1e-9)
    rho = v.to_density()
    for _ in range(5):
        for u, on in gates:
            v, rho = v.apply_unitary(u, on), rho.apply_unitary(u, on)
    psi = v.vector.reshape((2,) * n)
    worst = 0.0
    for i in range(n - 1):
        m = np.moveaxis(psi, (i, i + 1), (0, 1)).reshape(4, -1)
        worst = max(worst, maxabs(m @ m.conj().T, rho.ptrace(names[i:i + 2]).matrix))
    return {"qubits": n, "difference": worst}


# ---------------------------------------------------------------------- N8, N9
def ordering() -> dict:
    rho = partially_entangled(0.5)
    ua, ub = rotation((1, 0, 0.3), 0.9), rotation((0.2, 1, 0), 1.4)
    ad = ch.amplitude_damping(0.4)

    def final(alice, bob, swap=False):
        pr = [Protocol("A", ("A",), operations=[(0.5, o, "A", str(i)) for i, o in enumerate(alice)]),
              Protocol("B", ("B",), operations=[(0.5, o, "B", str(i)) for i, o in enumerate(bob)])]
        return simulate(Scenario(rho, pr[::-1] if swap else pr), [0.0, 0.5]).states[-1].matrix

    k = lambda u: np.kron(u, np.eye(2))                                             # noqa: E731
    explicit = sum(k(m @ ua) @ rho.matrix @ k(m @ ua).conj().T for m in ad.kraus)
    return {"parties_swapped": maxabs(final([ua, ad], [ub]), final([ua, ad], [ub], True)),
            "list_order_vs_explicit": maxabs(final([ua, ad], []), explicit), "other_order": maxabs(final([ad, ua], []), explicit)}


def false_signal(c) -> dict:
    """max over Alice's actions of D(rho_B) at the end, for deliberately bad numerics. Drives on both sides,
    local dissipation, no link: the exact value is 0."""
    k = c["false_signal"]
    rho = partially_entangled(0.5)
    base = [(0.8, X, "A"), (0.7, Z, "B")] + Pulse(4.0, 0.5, 2.0, "y", "gaussian", detuning=1.0).terms("B")
    diss = [(0.2, SIGMA_MINUS, "A"), (0.1, SIGMA_MINUS, "B")]
    actions = {"idle": (np.eye(2), []), "flip": (X, []), "fast drive": (np.eye(2), Pulse(25.0, 0.2, 2.5, "x", "cosine", detuning=5.0).terms("A"))}

    def final(name, **kw):
        u, extra = actions[name]
        return Lindbladian(Hamiltonian(AB, base + extra), diss).evolve(rho.apply_unitary(u, "A"), [0.0, 3.0], **kw)[-1]

    def spread(**kw):
        ref = final("idle", **kw).ptrace("B")
        return max(trace_distance(final(n, **kw).ptrace("B"), ref) for n in ("flip", "fast drive"))

    # accuracy lost by the same settings in the joint state, for scale
    good = final("fast drive", max_step=5e-4)
    return {"expm": {str(h): {"rho_B": spread(max_step=h), "joint_error": maxabs(final("fast drive", max_step=h).matrix, good.matrix)} for h in k["steps"]},
            "ode": {str(r): {"rho_B": spread(method="ode", rtol=r, atol=r * 1e-2, max_step=3.0),
                             "joint_error": maxabs(final("fast drive", method="ode", rtol=r, atol=r * 1e-2, max_step=3.0).matrix, good.matrix)} for r in k["rtols"]}}


# ---------------------------------------------------------------------- study
def _call(job):
    f, arg = job
    return globals()[f](*arg)


def run(cfg: dict):
    c = cfg
    jobs = [("step_convergence", (c,)), ("integrators", (c,)), ("trajectories", (c,)), ("bath_modes", (c,)), ("long_run", (c,)), ("ordering", ()), ("false_signal", (c,))]
    jobs += [("truncation", ((c, m),)) for m in reversed(c["truncation"]["photons"])]
    jobs += [("dimension", ((c, D),)) for D in reversed(c["dimensions"])] + [("representations", ((c, n),)) for n in reversed(c["qubits"])]
    with ProcessPoolExecutor(4) as ex:
        done = list(ex.map(_call, jobs))
    r = {f: d for (f, _), d in zip(jobs, done) if f not in ("truncation", "dimension", "representations")}
    for f in ("truncation", "dimension", "representations"):
        r[f] = [d for (n, _), d in zip(jobs, done) if n == f][::-1]
    i, lo = r["integrators"], r["long_run"]
    dop = list(i["dop853"].values())
    dec = lambda v: all(b <= a * 1.0001 or b < 1e-10 for a, b in zip(v[:-1], v[1:]))                    # noqa: E731
    bm = list(r["bath_modes"].values())
    fs = r["false_signal"]
    verdict = {
        "N1": all(abs(o - 2) <= 0.05 for s in r["step_convergence"].values() for o in s["orders"][-3:]),
        "N2": i["expm"] <= 1e-12 and i["krylov"] <= 1e-11 and dec(dop) and dop[-1] <= 1e-9 and i["qutip"] <= 1e-6,
        "N3": all(dec(list(t["error"].values())) and t["error"]["10"] <= 1e-6 for t in r["truncation"]),
        "N4": all(b < a for a, b in zip(bm[1:-1], bm[2:])) and bm[-1] <= 0.03,
        "N5": all(x["trace"] <= 1e-9 and x["min_eigenvalue"] >= -1e-12 for v in lo.values() for x in v) and all(x["error"] <= 1e-9 for x in lo["closed"]),
        "N6": all(d["choi_min"] >= -1e-11 * d["D"] and d["trace_condition"] <= 1e-11 and d["expm_vs_ode"] <= 1e-9 for d in r["dimension"]),
        "N7": all(d["difference"] <= 1e-11 for d in r["representations"]),
        "N8": max(r["ordering"]["parties_swapped"], r["ordering"]["list_order_vs_explicit"]) <= 1e-14 and r["ordering"]["other_order"] > 1e-2,
        "N9": all(v["rho_B"] <= 1e-13 for v in fs["expm"].values()) and all(v["rho_B"] <= 100 * float(k) for k, v in fs["ode"].items())}
    return {**r, "verdict": verdict}, {}


def figures(res, arrays, out) -> None:
    import matplotlib.pyplot as plt

    fig, ax = common.axes(3, 4.6)
    fig2, ax2 = common.axes(3, 4.6)
    C, M = common.COLORS, common.MARKERS
    a, b, c = ax
    for i, (k, s) in enumerate(res["step_convergence"].items()):
        a.loglog(s["step"], s["error"], M[i] + "-", color=C[i], lw=1.8, label=f"{k} pulse")
    h = np.array(res["config"]["steps"])
    a.loglog(h, 0.3 * res["step_convergence"]["cosine"]["error"][0] * (h / h[0]) ** 2, "--", color="#444444", lw=1.2, label="slope 2")
    a.set(xlabel="time step", ylabel="max error of rho", title="Midpoint rule for smooth pulses")
    it = res["integrators"]
    b.loglog([float(x) for x in it["dop853"]], list(it["dop853"].values()), "o-", color=C[0], lw=1.8, label="DOP853")
    for i, k in enumerate(("expm", "krylov", "qutip"), 1):
        b.axhline(it[k], color=C[i], lw=1.6, ls="--", label=k)
    b.invert_xaxis()
    b.set(xlabel="relative tolerance of the solver", ylabel="error vs 40-digit result", title="Integrators, t = 10")
    t = res["trajectories"]
    c.loglog([int(k) for k in t], list(t.values()), "o-", color=C[0], lw=1.8, label="quantum jumps")
    c.loglog([int(k) for k in t], [list(t.values())[0] * (250 / int(k)) ** 0.5 for k in t], "--", color="#444444", lw=1.2, label="slope -1/2")
    c.set(xlabel="number of trajectories", ylabel="error of rho", title="Stochastic representation")
    a2, b2, c2 = ax2
    for i, x in enumerate(res["truncation"]):
        a2.semilogy([int(k) for k in x["error"]], [max(v, 1e-14) for v in x["error"].values()], M[i] + "-", color=C[i], lw=1.8, label=f"{x['photons']} initial photons")
    a2.set(xlabel="n_max minus initial photons", ylabel="max error of rho_B", title="Truncation of a mode")
    bm = res["bath_modes"]
    b2.loglog([int(k) for k in bm], list(bm.values()), "o-", color=C[0], lw=1.8)
    b2.set(xlabel="number of bath modes", ylabel="max error of the population", title="Discretised Lorentzian bath")
    fs = res["false_signal"]["ode"]
    c2.loglog([float(k) for k in fs], [max(v["rho_B"], 1e-17) for v in fs.values()], "o-", color=C[1], lw=1.8, label="adaptive ODE solver")
    c2.axhline(max(v["rho_B"] for v in res["false_signal"]["expm"].values()), color=C[0], lw=1.8, ls="--", label="exponential propagator, step 0.2")
    c2.invert_xaxis()
    c2.set(xlabel="relative tolerance of the solver", ylabel="spurious change of rho_B", title="False signals from bad numerics")
    for x in (a, b, c, a2, c2):
        x.legend(frameon=False, fontsize=8)
    fig.savefig(out / "convergence_time.png", dpi=150)
    fig2.savefig(out / "convergence_space.png", dpi=150)
    plt.close("all")


def report(res: dict) -> str:
    e = lambda x: f"{x:.1e}"                                                        # noqa: E731
    row = lambda *a: "| " + " | ".join(str(x) for x in a) + " |"                      # noqa: E731
    L = ["# QHKC-sim v3, этап C5: таблицы прогона", "", f"Коммит `{res['commit']}`, {res['seconds']:.0f} с.", "", "## Предсказания", ""]
    L += common.verdict_table(res["config"]["predictions"], res["verdict"])
    L += ["", "## Шаг по времени (правило середины)", "", row("импульс", *[f"h = {h:g}" for h in res["config"]["steps"]], "порядок"), "|" + "---|" * 8]
    L += [row(k, *[e(x) for x in s["error"]], f"{s['orders'][-1]:.3f}") for k, s in res["step_convergence"].items()]
    i = res["integrators"]
    L += ["", "## Интеграторы против 40-значного результата, t = 10", "", "| Метод | ошибка |", "|---|---|", row("expm (умолчание)", e(i["expm"])), row("krylov", e(i["krylov"]))]
    L += [row(f"DOP853, rtol {k}", e(v)) for k, v in i["dop853"].items()] + [row("QuTiP mesolve (настройки этапа B)", e(i["qutip"]))]
    L += ["", "Квантовые траектории: " + ", ".join(f"N = {k}: {v:.1e}" for k, v in res["trajectories"].items()) + "."]
    ex = res["config"]["truncation"]["extra"]
    L += ["", "## Обрезка моды: ошибка ρ_B", "", row("фотонов в начале m", *[f"n_max = m + {x}" for x in ex]), "|" + "---|" * (len(ex) + 1)]
    L += [row(t["photons"], *[e(v) for v in t["error"].values()]) for t in res["truncation"]]
    L += ["", "## Число мод дискретной бани", "", row(*res["bath_modes"]), "|" + "---|" * len(res["bath_modes"]), row(*[e(v) for v in res["bath_modes"].values()])]
    L += ["", "## Долгая эволюция (последняя точка)", "", "| система | шагов | дрейф следа | эрмитовость | min собственное | ошибка |", "|---|---|---|---|---|---|"]
    L += [row(k, int(v[-1]["step"]), e(v[-1]["trace"]), e(v[-1]["hermiticity"]), e(v[-1]["min_eigenvalue"]), e(v[-1]["error"]) if "error" in v[-1] else "—") for k, v in res["long_run"].items()]
    L += ["", "## Размерность", "", "| D | expm против ОДУ | min собств. Чоя | сохранение следа | expm, с |", "|---|---|---|---|---|"]
    L += [row(d["D"], e(d["expm_vs_ode"]), e(d["choi_min"]), e(d["trace_condition"]), f"{d['seconds']:.2f}") for d in res["dimension"]]
    L += ["", "Матрица плотности против вектора состояния: " + ", ".join(f"{d['qubits']} кубитов {e(d['difference'])}" for d in res["representations"]) + ".",
          "", "Порядок операций: " + ", ".join(f"{k} = {e(v)}" for k, v in res["ordering"].items()) + ".",
          "", "## Ложный сигнал от плохой численной схемы (точное значение 0)", "", "| Схема | ложное изменение ρ_B | ошибка ρ_AB той же схемы |", "|---|---|---|"]
    fs = res["false_signal"]
    L += [row(f"expm, шаг {k}", e(v["rho_B"]), e(v["joint_error"])) for k, v in fs["expm"].items()] + [row(f"ОДУ, rtol {k}", e(v["rho_B"]), e(v["joint_error"])) for k, v in fs["ode"].items()]
    return "\n".join(L + ["", "![time](convergence_time.png)", "", "![space](convergence_space.png)", ""])


if __name__ == "__main__":
    common.study_main(__doc__, run, report, figures)
