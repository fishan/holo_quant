"""Second own experiment: A is transformed IN A RHYTHM (7.83 Hz), B is listened to at the same rhythm.

    python -m holo_quant.qhkc_ibm.keyed plan NAME --device D     simulate NAME [--test answer|late|crosstalk|hum]     trial NAME     submit NAME     fetch NAME     analyse NAME

One cycle of the rhythm is a round of 300 slots (0.43 ms each). The processor executes the slots in turn, one run of each, so the setting of A, fixed for a slot, is switched as a
square wave: half a cycle a = 1, half a cycle a = 0. The beginning of the cycle is drawn at random for every pair. Inside a slot the pair is prepared, transformed, measured and reset
40 times: the time in which the first experiment waited.

    silent    2/3 of the slots, entangled        A is not measured in 39 of 40 repetitions, only these are used for the question; the 40th measures both (CHSH)
    product   1/3 of the slots, not entangled    exactly the same pulses, only virtual phases differ

B's basis is random and balanced. Watchmen are qubits outside the pairs that show in every job which slot was executed before: without the right order there is no rhythm.

Rules, fixed before any run. For each pair and basis: amplitude of B at the frequency of the rhythm relative to the beginning of the pair's cycle, any delay allowed (cosine and sine).
    each      chi-square of all pairs                      together   chi-square of the weighted sum of all pairs
p = 2 x the smaller of the two; a signal is p < 0.01. Double frequency: a square wave does not contain it, it must stay silent (check of the noise estimate).
Hum: a rhythm common to all pairs that ignores their beginnings belongs to the chip or its surroundings, not to A.
"""
from __future__ import annotations

import argparse
import json
import math
import secrets
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2, ncx2

from . import __main__ as program, plan as planning
from .plan import ANGLE_A, ANGLE_B

SLOTS, REPEATS, HERTZ, WATCHMEN = 300, 40, 7.83, 4
ALPHA = 0.01
OVERHEAD = 3.5                                                                            # s per job, seen in the first experiment


# ====================================================================== plan
def make(name: str, device: str, paths, watchmen, jobs: int, rounds: int, seed: int, hertz: float = HERTZ) -> dict:
    """cells[job][pair][slot] = [entangled, a, b]; the last "job" is the short trial."""
    rng, half, cells, begin = np.random.default_rng(seed), SLOTS // 2, [], []
    for _ in range(jobs + 1):
        rows, starts = [], []
        for _ in paths:
            start = int(rng.integers(SLOTS))
            block = np.array([(e, b) for e, n in ((1, half // 3), (0, half // 6)) for b in (0, 1) for _ in range(n)])
            c = np.concatenate([np.column_stack([b[:, 0], np.full(half, a), b[:, 1]]) for a, b in ((1, rng.permutation(block)), (0, rng.permutation(block)))])
            rows.append(np.roll(c, start, axis=0).tolist())
            starts.append(start)
        cells.append(rows)
        begin.append(starts)
    body = {"name": name, "device": device, "hertz": hertz, "paths": [list(map(int, p)) for p in paths], "watchmen": list(map(int, watchmen)), "jobs": jobs, "rounds": rounds, "seed": seed,
            "cells": cells, "begin": begin, "flips": rng.integers(0, 2, (jobs + 1, len(watchmen), SLOTS)).tolist()}
    return {**body, "sha256": planning.digest(body)}


def watchmen_for(paths, edges, cost: dict, wanted: int = WATCHMEN) -> list[int]:
    """Good qubits outside the chains, preferably without a chain next to them."""
    used = {q for p in paths for q in p}
    near = {y for x, y in edges if x in used} | {x for x, y in edges if y in used}
    return sorted((q for q in cost if q not in used), key=lambda q: (q in near, cost[q]))[:wanted]


# ====================================================================== circuit: one, with parameters
def build(plan: dict, qubits: int, repeats: int = REPEATS):
    """Returns the circuit and its parameters in the order (source, A, B) per pair, then the watchmen."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import Parameter

    from .circuits import cx

    paths, guard = plan["paths"], plan["watchmen"]
    used = [q for p in paths for q in p]
    c = QuantumCircuit(QuantumRegister(qubits, "q"), *(ClassicalRegister(n, k) for k, n in (("b", len(paths) * repeats), ("a", len(paths)), ("before", len(guard)), ("after", len(guard)))))
    par = [[Parameter(f"{k}{g:02d}") for k in ("source", "alice", "bob")] for g in range(len(paths))]
    flip = [Parameter(f"flip{w}") for w in range(len(guard))]
    everything = used + guard
    for w, q in enumerate(guard):
        c.measure(q, c.cregs[2][w])                                                           # what the previous slot left
        c.reset(q)
    c.reset(used)
    c.barrier(everything)
    for r in range(repeats):
        c.reset(used)
        c.barrier(everything)
        for path, (source, _, _) in zip(paths, par):
            m = len(path) // 2
            c.sx(path[m])                                                                    # sx rz(pi/2) sx: |+>;  sx rz(pi) sx: |0>
            c.rz(source, path[m])
            c.sx(path[m])
            cx(c, path[m], path[m + 1])
            for x, y in [*zip(path[m + 1:], path[m + 2:]), *zip(path[m::-1], path[m - 1::-1])]:
                cx(c, x, y)
                cx(c, y, x)
        c.barrier(everything)
        for path, (_, a, b) in zip(paths, par):
            c.rz(a, path[0])
            c.sx(path[0])
            c.rz(b, path[-1])
            c.sx(path[-1])
        c.barrier(everything)
        for g, path in enumerate(paths):
            c.measure(path[-1], c.cregs[0][g * repeats + r])
            if r == repeats - 1:
                c.measure(path[0], c.cregs[1][g])
        c.barrier(everything)                                                                # A is reset only after B has been read
        c.reset(used)
        c.barrier(everything)
    for w, q in enumerate(guard):
        c.sx(q)
        c.rz(flip[w], q)
        c.sx(q)
        c.measure(q, c.cregs[3][w])
    return c, [p for row in par for p in row] + flip


def values(plan: dict, job: int) -> np.ndarray:
    """[slot, parameter]"""
    cells, flips = np.array(plan["cells"][job]), np.array(plan["flips"][job])
    out = [v for g in cells for v in (np.where(g[:, 0] == 1, np.pi / 2, np.pi), np.array(ANGLE_A)[g[:, 1]], np.array(ANGLE_B)[g[:, 2]])]
    return np.stack(out + [np.where(f == 1, 0.0, np.pi) for f in flips], -1)                  # sx rz(0) sx = x


def bind(circuit, order, table: np.ndarray) -> np.ndarray:
    """Qiskit takes the values in the order of circuit.parameters."""
    where = {p: k for k, p in enumerate(order)}
    return table[:, [where[p] for p in circuit.parameters]]


# ====================================================================== records
def unpack(array: np.ndarray, bits: int) -> np.ndarray:
    """BitArray data [slot, round, byte] -> [slot, round, bit]"""
    return np.stack([(array[..., array.shape[-1] - 1 - k // 8] >> (k % 8)) & 1 for k in range(bits)], -1).astype(np.uint8)


def reduce(plan: dict, data: dict, repeats: int = REPEATS) -> dict:
    """Counts per slot. ones [pair, slot]: B = 1 in the repetitions without a measurement of A; both [pair, slot, A, B]: the last repetition."""
    g, w = len(plan["paths"]), len(plan["watchmen"])
    b = unpack(data["b"], g * repeats).reshape(*data["b"].shape[:2], g, repeats)
    a = unpack(data["a"], g)
    both = np.stack([((a == x) & (b[..., -1] == y)).sum(1) for x in (0, 1) for y in (0, 1)], -1)
    return {"ones": b[..., :-1].sum((1, 3)).T, "runs": np.array(b.shape[1] * (repeats - 1)), "both": both.transpose(1, 0, 2).reshape(g, len(b), 2, 2),
            "before": unpack(data["before"], w), "after": unpack(data["after"], w)}


def order(before: np.ndarray, after: np.ndarray) -> dict:
    """[slot, round, watchman]: correlation of the state found with the state left by the supposed previous slot."""
    def corr(x, y):
        x, y = x.reshape(-1, x.shape[-1]).astype(float), y.reshape(-1, y.shape[-1]).astype(float)
        x, y = x - x.mean(0), y - y.mean(0)
        return float((x * y).sum() / max(math.sqrt((x ** 2).sum() * (y ** 2).sum()), 1e-9))

    return {"in turn": corr(np.concatenate([before[1:].swapaxes(0, 1).reshape(-1, before.shape[-1]), before[0, 1:]]),
                            np.concatenate([after[:-1].swapaxes(0, 1).reshape(-1, after.shape[-1]), after[-1, :-1]])),
            "one after another": corr(before[:, 1:], after[:, :-1])}


def in_turn(m: dict) -> bool:
    return m["in turn"] > 0.2 and m["in turn"] > 3 * abs(m["one after another"])


# ====================================================================== analysis
def wave(x: np.ndarray, phase: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Amplitudes (cosine, sine) and their covariance by least squares with a constant; the noise is taken from the scatter of the slots."""
    m = np.column_stack([np.ones(len(x)), np.cos(phase), np.sin(phase)])
    inv = np.linalg.inv(m.T @ m)
    c = inv @ m.T @ x
    return c[1:], inv[1:, 1:] * float(((x - m @ c) ** 2).sum() / (len(x) - 3))


def combine(parts) -> tuple[np.ndarray, np.ndarray]:
    weight = sum(np.linalg.inv(v) for _, v in parts)
    return np.linalg.solve(weight, sum(np.linalg.inv(v) @ c for c, v in parts)), np.linalg.inv(weight)


def bound(value: float, dof: int, level: float = 0.95) -> float:
    """Upper bound on the non-centrality, relative to the chance of so small a value without a signal: a lucky low chi-square does not give a bound of zero."""
    base = chi2.cdf(value, dof)
    return brentq(lambda lam: ncx2.cdf(value, dof, lam) / base - (1 - level), 1e-9, 1e7)


def arm(plan: dict, ones: np.ndarray, runs: int, jobs: list[int], pairs: list[int], entangled: int, harmonic: int = 1, keyed: bool = True) -> dict:
    """ones [job, pair, slot]"""
    table, slots = {}, np.arange(SLOTS)
    for g in pairs:
        for b in (0, 1):
            parts = []
            for k, j in enumerate(jobs):
                c = np.array(plan["cells"][j][g])
                m = (c[:, 0] == entangled) & (c[:, 2] == b)
                start = plan["begin"][j][g] if keyed else 0
                parts.append(wave(1 - ones[k, g, m] / runs, 2 * np.pi * harmonic * (slots[m] - start) / SLOTS))
            table[g, b] = combine(parts)
    square = lambda c, v: float(c @ np.linalg.solve(v, c))                                  # noqa: E731
    each = sum(square(*t) for t in table.values())
    total = [combine([table[g, b] for g in pairs]) for b in (0, 1)]
    dof = 2 * len(table)
    p = [float(chi2.sf(each, dof)), float(chi2.sf(sum(square(*t) for t in total), 4))]
    typical = math.sqrt(np.mean([np.trace(v) / 2 for _, v in table.values()]))
    unit = typical * math.sqrt(2 / dof) * np.pi / 2                                          # a square wave with difference d has the amplitude 2 d / pi
    return {"p": min(1.0, 2 * min(p)), "p_each": p[0], "p_together": p[1], "chi2": each, "dof": dof, "limit": unit * math.sqrt(bound(each, dof)),
            "size": unit * math.sqrt(max(each - dof, 0)), "together": [t[0].tolist() for t in total], "together_se": [np.sqrt(np.diag(t[1])).tolist() for t in total],
            "pairs": {f"{g}": [[*table[g, b][0].tolist(), math.sqrt(np.trace(table[g, b][1]) / 2)] for b in (0, 1)] for g in pairs}}


def chsh(plan: dict, both: np.ndarray, jobs: list[int]) -> list[dict]:
    out = []
    for g in range(len(plan["paths"])):
        n = np.zeros((2, 2, 2, 2))
        for k, j in enumerate(jobs):
            c = np.array(plan["cells"][j][g])
            for a in (0, 1):
                for b in (0, 1):
                    n[a, b] += both[k, g, (c[:, 0] == 1) & (c[:, 1] == a) & (c[:, 2] == b)].sum(0)
        total = n.sum((-1, -2))
        e = (n[..., 0, 0] + n[..., 1, 1] - n[..., 0, 1] - n[..., 1, 0]) / total
        out.append({"S": float(abs(e[0, 0] + e[1, 0] + e[0, 1] - e[1, 1])), "se": float(np.sqrt(((1 - e ** 2) / total).sum()))})
    return out


def analyse(plan: dict, data: list[dict], jobs: list[int]) -> dict:
    if planning.digest(plan) != plan["sha256"]:
        raise ValueError("the plan was changed after it had been made")
    orders = [order(d["before"], d["after"]) for d in data]
    s = chsh(plan, np.array([d["both"] for d in data]), jobs)
    good = [g for g, x in enumerate(s) if x["S"] - 3 * x["se"] > 2]
    out = {"order": orders, "chsh": s, "entangled": good, "jobs": len(jobs)}
    if not all(in_turn(m) for m in orders):
        return {**out, "verdict": "no rhythm"}
    if not good:
        return {**out, "verdict": "no entangled pair"}
    ones, runs = np.array([d["ones"] for d in data]), int(data[0]["runs"])
    f = lambda e, **k: arm(plan, ones, runs, jobs, good, e, **k)                            # noqa: E731
    out |= {"silent": f(1), "product": f(0), "double": f(1, harmonic=2), "hum": f(1, keyed=False), "runs_per_pair": int(runs * SLOTS * len(jobs) * 2 / 3)}
    q = out["silent"]
    if out["double"]["p"] < ALPHA / 10:
        verdict = "check failed"
    elif q["p"] >= ALPHA:
        verdict = "nothing heard"
    elif q["p_together"] >= ALPHA / 2 and out["hum"]["p_together"] < ALPHA:
        verdict = "hum"
    elif out["product"]["p"] < ALPHA:
        verdict = "crosstalk"
    elif out["product"]["limit"] >= q["size"]:
        verdict = "undecided"
    else:
        verdict = "unexplained"
    return {**out, "verdict": verdict}


TEXT = {**planning.TEXT, "no rhythm": "Процессор выполнял запуски не в том порядке, ритма не было. Вывод делать нельзя.",
        "nothing heard": "Вторая частица НЕ слышит ритма, в котором преобразуют первую.",
        "hum": "Ритм есть, но он общий для всех пар и не связан с тем, когда преобразуют первую частицу. Это гул чипа или окружения.",
        "check failed": "На двойной частоте, где сигнала быть не может, он есть: ошибка в данных или в программе. Вывод делать нельзя."}


def report(plan: dict, r: dict) -> str:
    L = [f"Опыт {plan['name']} на {plan['device']}: первую частицу преобразуют в ритме {r.get('hertz', plan['hertz']):.3f} Гц, заданий {r['jobs']}.", "", TEXT[r["verdict"]], "",
         "Порядок запусков по сторожевым кубитам (по кругу / подряд): " + "; ".join(f"{m['in turn']:.2f} / {m['one after another']:.2f}" for m in r["order"]),
         "", "Запутанность (больше 2 — пара запутана):"]
    L += [f"  кубиты {p[0]}–{p[-1]}: S = {c['S']:.3f} ± {c['se']:.3f}{'' if g in r['entangled'] else '   НЕ зачтена'}" for g, (p, c) in enumerate(zip(plan["paths"], r["chsh"]))]
    if "silent" in r:
        L += ["", f"Измерений второй частицы на пару: {r['runs_per_pair']}"]
        for k, name in (("silent", "ГЛАВНОЕ: связь есть, первая частица не измеряется"), ("product", "без связи, те же импульсы"), ("double", "проверка: двойная частота"), ("hum", "общий гул, не привязанный к действиям")):
            q = r[k]
            L.append(f"  {name}: p = {q['p']:.3g} (порог {ALPHA}; по парам {q['p_each']:.3g}, все вместе {q['p_together']:.3g}); разница между половинами цикла не больше {100 * q['limit']:.3f} %")
    return "\n".join(L)


# ====================================================================== simulation
def cells_of(plan: dict, device=None) -> np.ndarray:
    """Exact P(A, B) [pair, entangled, a, b, A, B] of the real circuit with one repetition, chain by chain, with the gate and reading errors of a processor model."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel

    noise = NoiseModel.from_backend(device) if device else None
    sim = AerSimulator(method="density_matrix", noise_model=noise)
    reading = {e["gate_qubits"][0][0]: np.array(e["probabilities"]) for e in noise.to_dict()["errors"] if e["type"] == "roerror"} if noise else {}
    circuits = []
    for path in plan["paths"]:
        c, par = build({"paths": [path], "watchmen": []}, max(path) + 1, 1)
        keep = [k for k, x in enumerate(c.data) if x.operation.name == "measure"][0]          # stop before the reading
        c.data = c.data[:keep]
        c.save_probabilities([path[0], path[-1]], label="p")
        circuits += [c.assign_parameters(dict(zip(par, (np.pi / 2 if e else np.pi, ANGLE_A[a], ANGLE_B[b])))) for e in (0, 1) for a in (0, 1) for b in (0, 1)]
    r = sim.run(circuits, shots=1).result()
    if not r.success:
        raise SystemExit(r.status)
    p = np.array([r.data(k)["p"].reshape(2, 2).T for k in range(len(circuits))]).reshape(len(plan["paths"]), 2, 2, 2, 2, 2)
    return np.stack([np.einsum("...xy,xu,yv->...uv", x, *(reading.get(q, np.eye(2)) for q in (path[0], path[-1]))) for x, path in zip(p, plan["paths"])])


def draw(plan: dict, prob: np.ndarray, job: int, rng, test: str = "none", size: float = 0.01, turn: bool = True) -> dict:
    """What a job returns, already reduced. ``size``: difference of B between the halves of the cycle."""
    c, n, slots = np.array(plan["cells"][job]), plan["rounds"], np.arange(SLOTS)
    p = prob[np.arange(len(c))[:, None], c[..., 0], c[..., 1], c[..., 2]]
    a = c[..., 1].astype(float)
    if test == "late":                                                                       # the answer comes a quarter of a cycle later
        a = np.roll(a, SLOTS // 4, axis=1)
    move = {"none": 0 * a, "answer": a * c[..., 0], "late": a * c[..., 0], "crosstalk": a,
            "hum": np.broadcast_to(0.5 + 0.5 * np.cos(2 * np.pi * slots / SLOTS + 1), a.shape)}[test] * size
    one = p[..., 1].sum(-1) + move
    runs = n * (REPEATS - 1)
    flips = np.array(plan["flips"][job]).T
    after = np.repeat(flips[:, None], n, 1)
    left = np.concatenate([np.zeros((1, after.shape[-1]), int), after.swapaxes(0, 1).reshape(-1, after.shape[-1])[:-1]]).reshape(n, SLOTS, -1).swapaxes(0, 1) if turn else after
    return {"ones": rng.binomial(runs, one), "runs": np.array(runs), "both": rng.multinomial(n, p.reshape(*a.shape, 4)).reshape(*a.shape, 2, 2),
            "before": left & (rng.random(left.shape) < 0.63), "after": after}


# ====================================================================== commands
def files(name: str):
    folder, plan = program.load(name)
    if "begin" not in plan:
        raise SystemExit("Это план другого опыта.")
    f = folder / "jobs.json"
    return folder, plan, json.loads(f.read_text()) if f.exists() else {}


def pause(circuit, target, hertz: float, extra: float = 0.0) -> float:
    """rep_delay that makes a round last one cycle; ``extra``: what the trial showed beyond the calculated length."""
    d = 1 / hertz / SLOTS - circuit.estimate_duration(target, unit="s") - extra
    if d < 2e-5:
        raise SystemExit("Схема не помещается в свой промежуток времени.")
    return round(d * 1e7) / 1e7


def cmd_plan(a) -> None:
    if (program.ROOT / a.name).exists():
        raise SystemExit("Опыт с таким именем уже есть. Выберите другое имя.")
    backend = program.fake_device(a.device) if a.device.startswith("fake_") else program.service().backend(a.device)
    if not {"cz", "sx", "rz", "reset"} <= set(backend.operation_names):
        raise SystemExit("Процессор не подходит: нужны cz, sx, rz и reset.")
    cost, edges = program.errors(backend), list(backend.coupling_map.get_edges())
    paths = [p for p in planning.choose_paths(edges, cost, a.pairs) if sum(cost[q] for q in p) < 1]
    rounds = int(a.seconds / a.jobs * a.hertz)
    plan = make(a.name, a.device, paths, watchmen_for(paths, edges, cost), a.jobs, rounds, a.seed if a.seed is not None else secrets.randbits(63), a.hertz)
    circuit, _ = build(plan, backend.num_qubits)
    length = circuit.estimate_duration(backend.target, unit="s")
    (program.ROOT / a.name).mkdir(parents=True)
    (program.ROOT / a.name / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    print(f"План {a.name}: {len(paths)} пар: " + ", ".join(f"{p[0]}–{p[-1]}" for p in paths) + f"; сторожевые кубиты {plan['watchmen']}")
    print(f"Ритм {a.hertz} Гц: {SLOTS} промежутков по {1e6 / a.hertz / SLOTS:.1f} мкс, схема {1e6 * length:.1f} мкс, пауза {1e6 * pause(circuit, backend.target, a.hertz):.1f} мкс.")
    print(f"Заданий {a.jobs} по {rounds} циклов; оценка {a.jobs * (rounds / a.hertz + OVERHEAD):.0f} с и проба {10 / a.hertz + OVERHEAD:.0f} с.")
    print(f"Измерений второй частицы на пару (главный вариант): {a.jobs * rounds * (REPEATS - 1) * SLOTS * 2 // 3}.\nSHA-256 плана: {plan['sha256']}")


def cmd_simulate(a) -> None:
    _, plan, _ = files(a.name)
    fake = plan["device"].startswith("fake_")
    prob, rng, jobs = cells_of(plan, program.fake_device(plan["device"]) if fake else None), np.random.default_rng(a.seed), list(range(plan["jobs"]))
    print(f"СИМУЛЯТОР ({'с шумами модели чипа' if fake else 'без шумов'}), искусственный эффект: {a.test}, {100 * a.size:g} %. Это проверка программы, не результат опыта.\n")
    print(report(plan, analyse(plan, [draw(plan, prob, j, rng, a.test, a.size) for j in jobs], jobs)))


def send(name: str, trial: bool) -> None:
    from qiskit_ibm_runtime import SamplerV2

    folder, plan, sent = files(name)
    if plan["device"].startswith("fake_"):
        raise SystemExit("Это план для симулятора, отправлять его некуда.")
    keys = ["trial"] if trial else [str(j) for j in range(plan["jobs"])]
    if any(k in sent for k in keys):
        raise SystemExit("Уже отправлено.")
    if not trial and not sent.get("trial", {}).get("ok"):
        raise SystemExit("Сначала проба: команды trial и fetch. Она проверяет порядок запусков.")
    s = program.service()
    left, rounds = program.free_seconds(s), 10 if trial else plan["rounds"]
    each = rounds / plan["hertz"] + OVERHEAD
    print(f"Бесплатного времени осталось {left:.0f} с; нужно около {each * len(keys):.0f} с.")
    if each * len(keys) * 1.05 > left:
        raise SystemExit("Времени не хватает, ничего не отправлено.")
    if input(f"Отправить на {plan['device']} заданий: {len(keys)}? Напишите «да»: ").strip().lower() != "да":
        raise SystemExit("Ничего не отправлено.")
    backend = s.backend(plan["device"])
    circuit, par = build(plan, backend.num_qubits)
    delay = pause(circuit, backend.target, plan["hertz"], 0.0 if trial else sent["trial"]["extra"])
    for k in keys:
        sampler = SamplerV2(mode=backend)
        o = sampler.options
        o.execution.rep_delay, o.execution.init_qubits, o.dynamical_decoupling.enable = delay, False, False
        o.twirling.enable_gates = o.twirling.enable_measure = False
        o.max_execution_time = math.ceil(each * 1.1) + 3
        job = sampler.run([(circuit, bind(circuit, par, values(plan, plan["jobs"] if trial else int(k))), rounds)])
        sent[k] = {"id": job.job_id(), "rep_delay": delay, "rounds": rounds}
        (folder / "jobs.json").write_text(json.dumps(sent, indent=1))
        print(f"{'проба' if trial else 'задание ' + k}: {job.job_id()}")


def cmd_fetch(a) -> None:
    folder, plan, sent = files(a.name)
    s = program.service()
    for k, r in sent.items():
        if "hertz" in r or "failed" in r:
            continue
        job = s.job(r["id"])
        state = str(job.status())
        print(f"{k}: {state}")
        if state in ("ERROR", "CANCELLED"):
            r["failed"] = state
        elif state == "DONE":
            answer = job.result()
            raw = {n: getattr(answer[0].data, n).array for n in ("b", "a", "before", "after")}
            np.savez_compressed(folder / f"raw_{k}.npz", **raw)
            d = reduce(plan, raw)
            t = program.timing(job, answer, SLOTS * r["rounds"])
            m = order(d["before"], d["after"])
            r.update(t, hertz=1 / t["period"] / SLOTS, order=m, ok=in_turn(m) and t["blocks"] == 1, used=job.usage(), extra=t["period"] - 1 / plan["hertz"] / SLOTS)
            print(f"   использовано {r['used']:.0f} с, ритм {r['hertz']:.3f} Гц, порядок {'верный' if r['ok'] else 'НЕ подходит'}: {m}")
        (folder / "jobs.json").write_text(json.dumps(sent, indent=1))


def cmd_analyse(a) -> None:
    folder, plan, sent = files(a.name)
    jobs = [j for j in range(plan["jobs"]) if "hertz" in sent.get(str(j), {})]
    if not jobs or len(jobs) + sum("failed" in sent.get(str(j), {}) for j in range(plan["jobs"])) < plan["jobs"]:
        raise SystemExit("Итог считается один раз, когда готовы все задания.")
    r = analyse(plan, [reduce(plan, dict(np.load(folder / f"raw_{j}.npz"))) for j in jobs], jobs)
    r["hertz"] = float(np.mean([sent[str(j)]["hertz"] for j in jobs]))
    text = report(plan, r)
    (folder / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    (folder / "result.txt").write_text(text, encoding="utf-8")
    print(text)


def main() -> None:
    p = argparse.ArgumentParser(prog="holo_quant.qhkc_ibm.keyed", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="command", required=True)
    q = s.add_parser("plan")
    q.add_argument("name")
    q.add_argument("--device", required=True)
    q.add_argument("--pairs", type=int, default=14)
    q.add_argument("--jobs", type=int, default=2)
    q.add_argument("--seconds", type=float, default=62, help="длительность всех записей вместе")
    q.add_argument("--hertz", type=float, default=HERTZ)
    q.add_argument("--seed", type=int)
    q.set_defaults(run=cmd_plan)
    q = s.add_parser("simulate")
    q.add_argument("name")
    q.add_argument("--test", choices=("none", "answer", "late", "crosstalk", "hum"), default="none")
    q.add_argument("--size", type=float, default=0.002)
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
