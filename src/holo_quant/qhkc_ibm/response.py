"""Fourth own experiment: strong actions on A and time for B to respond.

    python -m holo_quant.qhkc_ibm.response plan NAME --device D     simulate NAME [--test force|basis|crosstalk --size S]     trial NAME     submit NAME     fetch NAME     analyse NAME

In every repetition a pair is entangled, ONE of four things is done to A, B waits, then B is read along x, y or z:

    leave      nothing; A stays unmeasured until B has been read
    zero       A is measured along z and forced into 0
    one        A is measured along z and forced into 1
    tilted     A is measured along (1, 1, 1) / sqrt 3 and forced into 0

Questions (contrasts), each for three waiting times and three directions of B:

    force      one - zero       does B follow the state that is forced upon A?
    basis      tilted - zero    does B feel WHICH measurement was made? Gisin's "EPR telephone": possible if quantum mechanics is slightly nonlinear and B has time to evolve. The tilted
                                direction is needed: for z or x alone the effect of a nonlinearity along z cancels in the mean
    measured   leave - zero     does B feel THAT a measurement was made?

Two flips during the wait undo slow drifts of B's frequency; an evolution that depends on B's own state (epsilon <z> z) keeps adding up through them.
One third of the repetitions is made without entanglement by exactly the same pulses (only virtual phases differ): crosstalk. Actions, B's direction and the arm are random for every pair and
repetition; the waiting time is common to all pairs of a repetition.

Rules, fixed before any run. A pair counts if it is entangled: E(z, z) + E(t, t') > 1 by three standard errors at the shortest wait (at most 1 without entanglement; t is the part of the
tilted axis across z, t' its mirror at B). For every contrast: chi-square of all pairs and chi-square of the mean of the pairs, p = 2 x the smaller, then x 3 for three contrasts.
A signal is p < 0.01. It is crosstalk if the arm without entanglement gives it too, and undecided if the two arms do not differ with p < 0.01. The contrast "measured" has a known weakness: an unmeasured A keeps its correlation with B during B's reading, so a reading error that depends on A could imitate it.
"""
from __future__ import annotations

import argparse
import json
import math
import secrets
import sys
from functools import lru_cache

import numpy as np
from scipy.stats import chi2

from . import __main__ as program, journal, keyed, plan as planning

ACTIONS = ("leave", "zero", "one", "tilted")
CONTRASTS = {"force": ("one", "zero"), "basis": ("tilted", "zero"), "measured": ("leave", "zero")}
WAITS = (1e-6, 15e-6, 45e-6)                                                              # s, after the action has ended
AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1), "tilted": (3 ** -0.5,) * 3}
CIRCUITS, REPEATS, PAUSE, ALPHA, OVERHEAD = 120, 9, 5e-5, 0.01, 3.5


@lru_cache
def phases(axis: str) -> tuple[float, float]:
    """(alpha, phi): rz(alpha) sx rz(phi) sx turns the axis into z, so that a reading along z measures it. The same two pulses for every axis."""
    sx, best = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2, None
    pauli = [np.array(m) for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
    rz = lambda t: np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])                          # noqa: E731
    phi = math.pi - math.acos(AXES[axis][2])
    for sign in (1, -1):
        for alpha in np.arange(0, 2 * math.pi, math.pi / 4):
            u = sx @ rz(sign * phi) @ sx @ rz(alpha)
            measured = [np.trace(p @ u.conj().T @ pauli[2] @ u).real / 2 for p in pauli]
            miss = float(np.abs(np.array(measured) - AXES[axis]).sum())
            if best is None or miss < best[0] - 1e-9:
                best = (miss, float(alpha), float(sign * phi))
    if best[0] > 1e-6:
        raise ValueError(axis)
    return best[1:]


def make(name: str, device: str, paths, jobs: int, shots: int, seed: int) -> dict:
    """wait[job][circuit][repetition], cells[job][circuit][repetition][pair] = [entangled, action, direction of B]"""
    rng = np.random.default_rng(seed)
    block = np.array([(e, a, b) for e in (1, 1, 0) for a in range(4) for b in range(3)])     # 36 = one of each, entangled twice
    waits, cells = [], []
    for _ in range(jobs):
        w = np.stack([rng.permutation(np.repeat(range(len(WAITS)), REPEATS // len(WAITS))) for _ in range(CIRCUITS)])
        c = np.zeros((CIRCUITS, REPEATS, len(paths), 3), int)
        for g in range(len(paths)):
            for k in range(len(WAITS)):
                n = int((w == k).sum())
                c[w == k, g] = rng.permutation(np.tile(block, (n // len(block), 1)))
        waits.append(w.tolist())
        cells.append(c.tolist())
    body = {"name": name, "device": device, "kind": "response", "paths": [list(map(int, p)) for p in paths], "jobs": jobs, "shots": shots, "waits_s": list(WAITS), "seed": seed, "wait": waits, "cells": cells}
    return {**body, "sha256": planning.digest(body)}


# ====================================================================== circuits
def turn(c, q, axis: str) -> None:
    alpha, phi = phases(axis)
    c.rz(alpha, q)
    c.sx(q)
    c.rz(phi, q)
    c.sx(q)


def one_round(c, path, cell, wait_ticks: int, stage, action_ticks: int) -> None:
    """One stage of a repetition for one chain; the caller puts barriers between the stages."""
    from .circuits import cx

    entangled, action, b = cell
    name, a, z, m = ACTIONS[action], path[0], path[-1], len(path) // 2
    if stage == "share":
        c.sx(path[m])
        c.rz(math.pi / 2 if entangled else math.pi, path[m])
        c.sx(path[m])
        cx(c, path[m], path[m + 1])
        for x, y in [*zip(path[m + 1:], path[m + 2:]), *zip(path[m::-1], path[m - 1::-1])]:
            cx(c, x, y)
            cx(c, y, x)
    elif stage == "turn":
        turn(c, a, "tilted" if name == "tilted" else "z")
    elif stage == "force":                                                                   # after the measurement of A
        c.reset(a) if name != "leave" else c.delay(action_ticks, a, unit="dt")
    elif stage == "flip":
        if name == "one":
            c.x(a)
    elif stage == "wait":
        quarter = wait_ticks // 4
        c.delay(quarter, z, unit="dt")
        c.x(z)
        c.delay(wait_ticks - 2 * quarter, z, unit="dt")
        c.x(z)
        c.delay(quarter, z, unit="dt")
    elif stage == "direction":
        turn(c, z, "xyz"[b])


def ticks(seconds: float, dt: float) -> int:
    return round(seconds / dt / 16) * 16


def build(plan: dict, job: int, number: int, qubits: int, target):
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    paths, waits, cells = plan["paths"], plan["wait"][job][number], plan["cells"][job][number]
    used, reps = [q for p in paths for q in p], len(waits)
    c = QuantumCircuit(QuantumRegister(qubits, "q"), ClassicalRegister(len(paths) * reps, "b"), ClassicalRegister(len(paths) * reps, "a"))
    reset, dt = ticks(target["reset"][(paths[0][0],)].duration, target.dt), target.dt
    for r in range(reps):
        for _ in range(2):
            c.reset(used)
            c.barrier(used)
        for stage in ("share", "turn", "measure", "force", "flip", "wait", "direction"):
            for g, path in enumerate(paths):
                if stage == "measure":
                    if ACTIONS[cells[r][g][1]] != "leave":
                        c.measure(path[0], c.cregs[1][g * reps + r])
                else:
                    one_round(c, path, cells[r][g], ticks(plan["waits_s"][waits[r]], dt), stage, reset)
            c.barrier(used)
        for g, path in enumerate(paths):
            c.measure(path[-1], c.cregs[0][g * reps + r])
        c.barrier(used)
    return c


# ====================================================================== records and analysis
def reduce(b: np.ndarray, a: np.ndarray, pairs: int, reps: int = REPEATS) -> np.ndarray:
    """BitArray data of one circuit [shot, byte] -> counts [repetition, pair, A, B]"""
    x, y = (keyed.unpack(v, pairs * reps).reshape(len(v), pairs, reps) for v in (a, b))
    return np.stack([((x == i) & (y == k)).sum(0).T for i in (0, 1) for k in (0, 1)], -1).reshape(reps, pairs, 2, 2)


def table(plan: dict, counts: np.ndarray, jobs: list[int], g: int, entangled: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Mean of B = 0 [wait, direction, action], its variance (one noise level per pair and arm, from the scatter of the repetitions) and the degrees of freedom."""
    c, w = np.array([plan["cells"][j] for j in jobs])[:, :, :, g], np.array([plan["wait"][j] for j in jobs])
    n = counts[:, :, :, g].sum((-1, -2))
    x, use = counts[:, :, :, g, :, 0].sum(-1) / n, c[..., 0] == entangled
    mean, size, rest = np.zeros((len(WAITS), 3, 4)), np.zeros((len(WAITS), 3, 4)), 0.0
    level = np.zeros((len(WAITS), 3))
    for k in range(len(WAITS)):
        for b in range(3):
            total = 0.0
            for a in range(4):
                v = x[use & (w == k) & (c[..., 2] == b) & (c[..., 1] == a)]
                mean[k, b, a], size[k, b, a] = v.mean(), len(v)
                total += ((v - v.mean()) ** 2).sum()
            level[k, b] = total / (size[k, b].sum() - 4)
            rest += size[k, b].sum() - 4
    return mean, level[..., None] / size, int(rest / 9)


def contrast(tables: list, action: str, reference: str, minus: list | None = None) -> dict:
    """``minus``: tables of the arm without entanglement, to test whether the two arms differ."""
    i, k = ACTIONS.index(action), ACTIONS.index(reference)
    d = np.array([m[..., i] - m[..., k] for m, _, _ in tables])                             # [pair, wait, direction]
    v = np.array([s[..., i] + s[..., k] for _, s, _ in tables])
    if minus is not None:
        d = d - np.array([m[..., i] - m[..., k] for m, _, _ in minus])
        v = v + np.array([s[..., i] + s[..., k] for _, s, _ in minus])
    dof = tables[0][2]
    each, mean, var = float((d ** 2 / v).sum() * (dof - 2) / dof), d.mean(0), v.sum(0) / len(d) ** 2
    p = [float(chi2.sf(each, d.size)), float(chi2.sf((mean ** 2 / var).sum(), mean.size))]
    unit = math.sqrt(float(v.mean()) / d.size)
    return {"p": min(1.0, 2 * min(p) * len(CONTRASTS)), "p_each": p[0], "p_together": p[1], "limit": unit * math.sqrt(keyed.bound(each, d.size)),
            "mean": mean.tolist(), "se": np.sqrt(var).tolist()}


def entanglement(plan: dict, counts: np.ndarray, jobs: list[int], g: int) -> dict:
    """E(z, z) + E(t, t') at the shortest wait: above 1 only with entanglement."""
    c, w = np.array([plan["cells"][j] for j in jobs])[:, :, :, g], np.array([plan["wait"][j] for j in jobs])
    n, e, v = counts[:, :, :, g], {}, {}
    for name in ("z", "tilted"):
        action = np.isin(c[..., 1], [ACTIONS.index(x) for x in (("zero", "one") if name == "z" else ("tilted",))])
        for b in range(3):
            x = n[(w == 0) & (c[..., 0] == 1) & (c[..., 2] == b) & action].sum(0)
            e[name, b] = float((x[0, 0] + x[1, 1] - x[0, 1] - x[1, 0]) / x.sum())
            v[name, b] = (1 - e[name, b] ** 2) / x.sum()
    across = {b: (3 ** 0.5 * e["tilted", b] - e["z", b]) / 2 ** 0.5 for b in (0, 1)}         # A along t = (x + y) / sqrt 2
    witness = e["z", 2] + (across[0] - across[1]) / 2 ** 0.5
    var = v["z", 2] + sum((3 * v["tilted", b] + v["z", b]) / 4 for b in (0, 1))
    return {"witness": witness, "se": math.sqrt(var), "Ezz": e["z", 2]}


def analyse(plan: dict, counts: np.ndarray, jobs: list[int]) -> dict:
    """counts [job, circuit, repetition, pair, A, B]"""
    if planning.digest(plan) != plan["sha256"]:
        raise ValueError("the plan was changed after it had been made")
    link = [entanglement(plan, counts, jobs, g) for g in range(len(plan["paths"]))]
    good = [g for g, x in enumerate(link) if x["witness"] - 3 * x["se"] > 1]
    out = {"entanglement": link, "entangled": good, "jobs": len(jobs), "repetitions_per_pair": int(counts[..., 0, :, :].sum())}
    if not good:
        return {**out, "verdict": {k: "no entangled pair" for k in CONTRASTS}}
    silent, product = ([table(plan, counts, jobs, g, e) for g in good] for e in (1, 0))
    out["entangled_arm"] = {k: contrast(silent, *v) for k, v in CONTRASTS.items()}
    out["product_arm"] = {k: contrast(product, *v) for k, v in CONTRASTS.items()}
    out["difference"] = {k: contrast(silent, *v, minus=product) for k, v in CONTRASTS.items()}
    out["alone"] = np.mean([m for m, _, _ in silent], 0).tolist()
    out["verdict"] = {}
    for k in CONTRASTS:
        a, b = out["entangled_arm"][k], out["product_arm"][k]
        out["verdict"][k] = "nothing" if a["p"] >= ALPHA else "crosstalk" if b["p"] < ALPHA else "unexplained" if out["difference"][k]["p"] < ALPHA else "undecided"
    return out


ASK = {"force": "следует ли вторая за состоянием, в которое насильно ставят первую (1 или 0)", "basis": "чувствует ли вторая, КАК измерили первую (наклонно или прямо)",
       "measured": "чувствует ли вторая, ЧТО первую вообще измерили"}
SAY = {"nothing": "нет", "crosstalk": "связь внутри чипа, видна и без запутанности", "undecided": "сигнал есть, но данных мало, чтобы отличить его от помехи чипа", "unexplained": "НЕОБЪЯСНЁННЫЙ СИГНАЛ, ещё не открытие: повторить",
       "no entangled pair": "нет запутанных пар, проверка невозможна"}


def report(plan: dict, r: dict) -> str:
    L = [f"Опыт {plan['name']} на {plan['device']}: заданий {r['jobs']}, повторов на пару {r['repetitions_per_pair']}.", "", "Запутанность (больше 1 — пара запутана):"]
    L += [f"  кубиты {p[0]}–{p[-1]}: {x['witness']:.3f} ± {x['se']:.3f}{'' if g in r['entangled'] else '   НЕ зачтена'}" for g, (p, x) in enumerate(zip(plan["paths"], r["entanglement"]))]
    for k in CONTRASTS:
        L += ["", f"{ASK[k]}: {SAY[r['verdict'][k]]}"]
        if "entangled_arm" in r:
            a, b = r["entangled_arm"][k], r["product_arm"][k]
            L += [f"  связь есть: p = {a['p']:.3g} (порог {ALPHA}), средний сдвиг не больше {100 * a['limit']:.3f} %; без связи: p = {b['p']:.3g}, не больше {100 * b['limit']:.3f} %"]
            L += [f"    ожидание {1e6 * plan['waits_s'][w]:.0f} мкс: " + ", ".join(f"{'xyz'[d]} {100 * a['mean'][w][d]:+.3f} ± {100 * a['se'][w][d]:.3f} %" for d in range(3)) for w in range(len(WAITS))]
    return "\n".join(L)


# ====================================================================== simulation
def exact(plan: dict, device=None) -> np.ndarray:
    """P(A, B) [pair, entangled, action, direction, A, B] with the gate and reading errors of a processor model. What happens to A after its measurement and the wait of B are left out: by
    quantum mechanics they do not change these numbers (the full circuit is compared with them in the tests). Decay during the wait is not included."""
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel

    noise = NoiseModel.from_backend(device) if device else None
    sim = AerSimulator(method="density_matrix", noise_model=noise)
    reading = {e["gate_qubits"][0][0]: np.array(e["probabilities"]) for e in noise.to_dict()["errors"] if e["type"] == "roerror"} if noise else {}
    cells, circuits = [(e, a, b) for e in (0, 1) for a in range(4) for b in range(3)], []
    for path in plan["paths"]:
        for cell in cells:
            c = QuantumCircuit(max(path) + 1)
            for stage in ("share", "turn", "direction"):
                one_round(c, path, cell, 0, stage, 0)
            c.save_probabilities([path[0], path[-1]], label="p")
            circuits.append(c)
    r = sim.run(circuits, shots=1).result()
    if not r.success:
        raise SystemExit(r.status)
    p = np.array([r.data(k)["p"].reshape(2, 2).T for k in range(len(circuits))]).reshape(len(plan["paths"]), 2, 4, 3, 2, 2)
    p = np.stack([np.einsum("...xy,xu,yv->...uv", x, *(reading.get(q, np.eye(2)) for q in (path[0], path[-1]))) for x, path in zip(p, plan["paths"])])
    p[:, :, 0] = np.stack([p[:, :, 0].sum(-2), np.zeros_like(p[:, :, 0, :, 0])], -2)         # "leave": A has no record
    return p


def full(plan: dict, shots: int = 4000) -> np.ndarray:
    """The same numbers sampled from the complete circuit of one repetition, without noise; slow, for the tests."""
    from qiskit_aer import AerSimulator

    target, out, sim = program.fake_device("fake_kingston").target, [], AerSimulator(method="statevector", seed_simulator=1)
    for path in plan["paths"]:
        cells = [(e, a, b) for e in (0, 1) for a in range(4) for b in range(3)]
        r = sim.run([build({"paths": [path], "waits_s": [1e-6], "wait": [[[0]]], "cells": [[[[c]]]]}, 0, 0, max(path) + 1, target) for c in cells], shots=shots).result()
        out += [[[r.get_counts(k).get(f"{i} {j}", 0) / shots for j in (0, 1)] for i in (0, 1)] for k in range(len(cells))]
    return np.array(out).reshape(len(plan["paths"]), 2, 4, 3, 2, 2)


def draw(plan: dict, prob: np.ndarray, job: int, rng, test: str = "none", size: float = 0.0) -> np.ndarray:
    c, w = np.array(plan["cells"][job]), np.array(plan["wait"][job])
    p = prob[np.arange(c.shape[2]), c[..., 0], c[..., 1], c[..., 2]].copy()
    grow = np.array(plan["waits_s"])[w][..., None] / plan["waits_s"][-1]
    move = {"none": 0, "force": (c[..., 1] == 2) & (c[..., 0] == 1) & (c[..., 2] == 2), "basis": grow * ((c[..., 1] == 3) & (c[..., 0] == 1) & (c[..., 2] == 1)), "crosstalk": c[..., 1] == 2}[test] * size
    part = p[..., 1] * np.broadcast_to(move / np.maximum(p[..., 1].sum(-1), 1e-9), p.shape[:3])[..., None]
    p[..., 1] -= part
    p[..., 0] += part
    p = np.clip(p, 0, 1).reshape(*c.shape[:3], 4)
    return rng.multinomial(plan["shots"], p / p.sum(-1, keepdims=True)).reshape(*c.shape[:3], 2, 2)


# ====================================================================== commands
def files(name: str):
    folder, plan = program.load(name)
    if plan.get("kind") != "response":
        raise SystemExit("Это план другого опыта.")
    f = folder / "jobs.json"
    return folder, plan, json.loads(f.read_text()) if f.exists() else {}


def round_seconds(plan: dict, backend) -> float:
    return float(np.mean([build(plan, 0, k, backend.num_qubits, backend.target).estimate_duration(backend.target, unit="s") for k in range(4)])) + PAUSE


def cmd_plan(a) -> None:
    if (program.ROOT / a.name).exists():
        raise SystemExit("Опыт с таким именем уже есть. Выберите другое имя.")
    backend, paths, _ = keyed.choose(a.device, a.pairs)
    slot = round_seconds(make("x", a.device, paths, 1, 1, 0), backend)
    shots = int((a.seconds / a.jobs - OVERHEAD) / slot / CIRCUITS)
    if shots < 50:
        raise SystemExit("Слишком мало времени.")
    plan = {**make(a.name, a.device, paths, a.jobs, shots, a.seed if a.seed is not None else secrets.randbits(63))}
    plan["job_seconds"] = shots * slot * CIRCUITS + OVERHEAD
    plan["sha256"] = planning.digest(plan)
    keyed.store(plan)
    print(f"План {a.name}: {len(paths)} пар: " + ", ".join(f"{p[0]}–{p[-1]}" for p in paths))
    print(f"Ожидание второй частицы: {', '.join(f'{1e6 * w:.0f}' for w in WAITS)} мкс. Заданий {a.jobs} по {CIRCUITS} схем × {shots} запусков × {REPEATS} повторов, {a.jobs * plan['job_seconds']:.0f} с и проба 4 с.")
    print(f"Повторов на пару: {a.jobs * CIRCUITS * shots * REPEATS}. SHA-256 плана: {plan['sha256']}")


def cmd_simulate(a) -> None:
    _, plan, _ = files(a.name)
    prob, rng, jobs = exact(plan, program.fake_device(plan["device"]) if plan["device"].startswith("fake_") else None), np.random.default_rng(a.seed), list(range(plan["jobs"]))
    print(f"СИМУЛЯТОР, искусственный эффект: {a.test}, {100 * a.size:g} %. Это проверка программы, не результат опыта.\n")
    print(report(plan, analyse(plan, np.array([draw(plan, prob, j, rng, a.test, a.size) for j in jobs]), jobs)))


def send(name: str, trial: bool) -> None:
    from qiskit_ibm_runtime import SamplerV2

    folder, plan, sent = files(name)
    if plan["device"].startswith("fake_"):
        raise SystemExit("Это план для симулятора, отправлять его некуда.")
    keys = ["trial"] if trial else [str(j) for j in range(plan["jobs"])]
    if any(k in sent for k in keys):
        raise SystemExit("Уже отправлено.")
    if not trial and not sent.get("trial", {}).get("ok"):
        raise SystemExit("Сначала проба: команды trial и fetch.")
    s = keyed.allowed(5.0 if trial else plan["job_seconds"] * len(keys), len(keys), plan["device"])
    backend, shots = s.backend(plan["device"]), 10 if trial else plan["shots"]
    for k in keys:
        sampler = SamplerV2(mode=backend)
        o = sampler.options
        o.execution.rep_delay, o.execution.init_qubits, o.dynamical_decoupling.enable = PAUSE, False, False
        o.twirling.enable_gates = o.twirling.enable_measure = False
        o.max_execution_time = 15 if trial else math.ceil(plan["job_seconds"] * 1.1) + 3
        circuits = [build(plan, 0 if trial else int(k), n, backend.num_qubits, backend.target) for n in range(CIRCUITS)]
        journal.before_sending(folder, k, backend, circuits, None, keyed.settings(o), shots)
        job = sampler.run(circuits, shots=shots)
        sent[k] = {"id": job.job_id(), "shots": shots}
        (folder / "jobs.json").write_text(json.dumps(sent, indent=1))
        journal.write(folder, "sent", job=k)
        print(f"{'проба' if trial else 'задание ' + k}: {job.job_id()}")


def cmd_fetch(a) -> None:
    folder, plan, sent = files(a.name)
    s = program.service()
    for k, r in sent.items():
        if "ok" in r or "failed" in r:
            continue
        job = s.job(r["id"])
        state = str(job.status())
        print(f"{k}: {state}")
        if state in ("ERROR", "CANCELLED"):
            r["failed"] = state
            journal.write(folder, "failed", job=k, state=state)
        elif state == "DONE":
            answer = job.result()
            np.savez_compressed(folder / f"raw_{k}.npz", b=np.array([x.data.b.array for x in answer]), a=np.array([x.data.a.array for x in answer]))
            counts = np.array([reduce(x.data.b.array, x.data.a.array, len(plan["paths"])) for x in answer])
            np.savez_compressed(folder / f"counts_{k}.npz", counts=counts)
            r.update(ok=bool(np.all(counts.sum((-1, -2)) == r["shots"])), used=job.usage())
            print(f"   использовано {r['used']:.0f} с, данные {'полные' if r['ok'] else 'НЕ полные'}")
            journal.received(folder, k, job, [f"raw_{k}.npz", f"counts_{k}.npz"], used=r["used"])
        (folder / "jobs.json").write_text(json.dumps(sent, indent=1))


def cmd_analyse(a) -> None:
    folder, plan, sent = files(a.name)
    state = [sent.get(str(j), {}) for j in range(plan["jobs"])]
    if not all("ok" in r or "failed" in r for r in state) or not any(r.get("ok") for r in state):
        raise SystemExit("Итог считается один раз, когда готовы все задания.")
    jobs = [j for j, r in enumerate(state) if r.get("ok")]
    r = analyse(plan, np.array([np.load(folder / f"counts_{j}.npz")["counts"] for j in jobs]), jobs)
    (folder / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    (folder / "result.txt").write_text(report(plan, r), encoding="utf-8")
    journal.write(folder, "result", ["result.json", "result.txt"], jobs=jobs)
    print(report(plan, r))


def main() -> None:
    p = argparse.ArgumentParser(prog="holo_quant.qhkc_ibm.response", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="command", required=True)
    q = s.add_parser("plan")
    q.add_argument("name")
    q.add_argument("--device", required=True)
    q.add_argument("--pairs", type=int, default=14)
    q.add_argument("--jobs", type=int, default=4)
    q.add_argument("--seconds", type=float, default=280)
    q.add_argument("--seed", type=int)
    q.set_defaults(run=cmd_plan)
    q = s.add_parser("simulate")
    q.add_argument("name")
    q.add_argument("--test", choices=("none", "force", "basis", "crosstalk"), default="none")
    q.add_argument("--size", type=float, default=0.005)
    q.add_argument("--seed", type=int, default=1)
    q.set_defaults(run=cmd_simulate)
    for name, f in (("trial", lambda a: send(a.name, True)), ("submit", lambda a: send(a.name, False)), ("fetch", cmd_fetch), ("analyse", cmd_analyse)):
        q = s.add_parser(name)
        q.add_argument("name")
        q.set_defaults(run=f)
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a.run(a)


if __name__ == "__main__":
    main()
