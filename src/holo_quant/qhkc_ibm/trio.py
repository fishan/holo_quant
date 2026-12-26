"""Sixth own experiment: one A linked with two B. Free of each other at first, do B1 and B2 begin to agree when A is turned or read? The owner's idea.

    python -m holo_quant.qhkc_ibm.trio plan NAME --device D     simulate NAME [--test turn|read|crosstalk --size S]     submit NAME [--jobs N]     fetch NAME     analyse NAME     again FOLDER

Three particles in the state (|000> + |111>) / sqrt 2, A in the middle. Read along 90 degrees, B1 and B2 agree in 50 % of cases: they are free of each other. If A is turned by 90 degrees and read, a full
link between B1 and B2 appears every time, of one of two kinds: they always agree if A gave 0 and always disagree if A gave 1. If A is read without the turn, no such link appears. Sorted by the
results of A this must be seen, which proves that the action of A does create the link. Without sorting known physics leaves 50 % whatever is done to A. That is what is tested.

In every repetition A is turned by 0 or 90 degrees, at random and separately for each triple. In a half of the repetitions A is then read and set to 0 before B1 and B2 are turned and read; in the
other half A is not read, and B waits just as long. A third of the cells are triples without a link, with the same pulses: there B1 and B2 are free of each other as well.

Rules, fixed before any run. A triple counts if |XXX| + (Z1 Z2 + Z2 Z3 + Z1 Z3) / 2 > 3/2 by three standard errors: possible only if all three are linked together (Toth and Guehne). Two questions: does
the share of B1 = B2 depend on the turn of A, when A is not read and when it is. Two statistics each: for every triple and on average. Reference: the turns are reshuffled among the slots of the
same kind. p is multiplied by 2 for the two questions; a signal is p < 0.01. It is crosstalk if the triples without a link give a signal too. The difference between "read" and "not read" is reported
and decides nothing, because its order is not random.
"""
from __future__ import annotations

import argparse
import json
import math
import secrets
import sys
from pathlib import Path

import numpy as np

from . import __main__ as program, journal, keyed, partial, plan as planning, response

REPEATS, PAUSE, OVERHEAD, ALPHA, SLOTS = 40, 3e-5, 3.2, 0.01, 288
AXIS = ("z", "x")
# cell of a triple in a slot: (linked, direction of B: 0 = z, 1 = 90 degrees, turn of A: 0 or 90 degrees) and how many of the 288 slots have it
CELLS = {(1, 1, 0): 72, (1, 1, 1): 72, (1, 0, 0): 24, (1, 0, 1): 24, (0, 1, 0): 36, (0, 1, 1): 36, (0, 0, 0): 12, (0, 0, 1): 12}
QUESTIONS = ("not read", "read")
EQUAL = np.array([1, -1, -1, 1])


def reading(repeats: int = REPEATS) -> np.ndarray:
    """True for the repetitions in which A is read: a half of them, mixed, the same in every slot"""
    return np.random.default_rng(6).permutation(np.arange(repeats) % 2 == 0)


def make(name: str, device: str, paths, jobs: int, rounds: int, seed: int) -> dict:
    """cells[job][slot][triple] = [linked, direction of B, turn of A]"""
    rng, all_cells = np.random.default_rng(seed), np.repeat(np.array(list(CELLS)), list(CELLS.values()), axis=0)
    cells = [np.stack([all_cells[rng.permutation(SLOTS)] for _ in paths], 1).tolist() for _ in range(jobs)]
    body = {"name": name, "device": device, "kind_of_plan": "trio", "paths": [list(map(int, p)) for p in paths], "jobs": jobs, "rounds": rounds, "seed": seed, "cells": cells}
    return {**body, "sha256": planning.digest(body)}


# ====================================================================== circuit: one, with parameters
def build(plan: dict, qubits: int, target=None, repeats: int = REPEATS, measure: bool = True):
    """Chain B1 - . - A - . - B2. Parameters of every triple: phases of the source (2), of A (2) and of both B (2)."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import Parameter

    from .circuits import cx

    paths, read = plan["paths"], reading(repeats)
    used, par = [q for p in paths for q in p], [[Parameter(f"t{g:02d}_{n}") for n in ("source_phi", "source_beta", "a_alpha", "a_phi", "b_alpha", "b_phi")] for g in range(len(paths))]
    c = QuantumCircuit(QuantumRegister(qubits, "q"), ClassicalRegister(2 * len(paths) * repeats, "b"), ClassicalRegister(len(paths) * max(1, int(read.sum())), "a"))
    ends = [q for p in paths for q in (p[0], p[-1])]

    def turn(q, alpha, phi):
        c.rz(alpha, q)
        c.sx(q)
        c.rz(phi, q)
        c.sx(q)

    n = 0
    for r in range(repeats):
        for _ in range(2):
            c.reset(used)
            c.barrier(used)
        for p, v in zip(paths, par):
            c.sx(p[2])
            c.rz(v[0], p[2])
            c.sx(p[2])
            c.rz(v[1], p[2])
            for near, far in ((p[1], p[0]), (p[3], p[4])):
                cx(c, p[2], near)
                cx(c, near, far)                                                             # the target is in |0>: two CNOTs move a state
                cx(c, far, near)
        c.barrier(used)                                                                      # the triple is linked, its particles are separate from here on
        for p, v in zip(paths, par):
            turn(p[2], v[2], v[3])
        c.barrier(used)
        if measure:
            for step in ("measure", "reset"):                                                # the same length with and without reading; two flips of B remove the slow drift of its frequency
                for g, p in enumerate(paths):
                    if not read[r]:
                        c.delay(response.ticks(target[step][(p[2],)].duration, target.dt), p[2], unit="dt")
                    elif step == "measure":
                        c.measure(p[2], c.cregs[1][g * int(read.sum()) + n])
                    else:
                        c.reset(p[2])
                c.barrier(used)
                c.x(ends)
                c.barrier(used)
        for p, v in zip(paths, par):
            for q in (p[0], p[4]):
                turn(q, v[4], v[5])
        c.barrier(used)
        if measure:
            for g, p in enumerate(paths):
                for i, q in enumerate((p[0], p[4])):
                    c.measure(q, c.cregs[0][(2 * g + i) * repeats + r])
            c.barrier(used)
        n += int(read[r])
    return c, [p for row in par for p in row]


def phases(linked: int, direction: int, turn: int) -> tuple:
    return (*partial.source(0.5 * linked), *response.phases(AXIS[turn]), *response.phases(AXIS[direction]))


def values(plan: dict, job: int) -> np.ndarray:
    """[slot, parameter]"""
    table = {k: phases(*k) for k in CELLS}
    return np.array([[v for cell in slot for v in table[tuple(cell)]] for slot in plan["cells"][job]])


# ====================================================================== records
def reduce(b: np.ndarray, a: np.ndarray, triples: int, repeats: int = REPEATS) -> dict:
    """BitArray data [slot, round, byte] -> counts: not read [slot, triple, B1 B2], read [slot, triple, A B1 B2]"""
    read = reading(repeats)
    x = keyed.unpack(b, 2 * triples * repeats).reshape(*b.shape[:2], triples, 2, repeats)
    y = keyed.unpack(a, triples * int(read.sum())).reshape(*a.shape[:2], triples, -1)
    both = 2 * x[..., 0, :] + x[..., 1, :]
    three = 4 * y + both[..., read]
    return {"not read": np.stack([(both[..., ~read] == v).sum((1, 3)) for v in range(4)], -1), "read": np.stack([(three == v).sum((1, 3)) for v in range(8)], -1)}


# ====================================================================== analysis
def pairs_only(counts: np.ndarray) -> np.ndarray:
    """Counts of B1 B2, the results of A not looked at"""
    return counts.reshape(*counts.shape[:-1], -1, 4).sum(-2)


def linked(plan: dict, data: list[dict], jobs: list[int]) -> list[dict]:
    """|XXX| + (sum of three ZZ) / 2 of every triple, from the repetitions with A read"""
    cells, n = np.concatenate([plan["cells"][j] for j in jobs]), np.concatenate([d["read"] for d in data])
    s, out = 1 - 2 * ((np.arange(8)[:, None] >> np.array([2, 1, 0])) & 1), []                 # [result, particle]
    for g in range(n.shape[1]):
        x, z = (n[(cells[:, g] == k).all(1), g].sum(0) for k in ((1, 1, 1), (1, 0, 0)))
        value = [(x * s.prod(1)).sum() / x.sum(), (z * (s[:, 0] * s[:, 1] + s[:, 1] * s[:, 2] + s[:, 0] * s[:, 2])).sum() / z.sum() / 2]
        spread = (z * ((s[:, 0] * s[:, 1] + s[:, 1] * s[:, 2] + s[:, 0] * s[:, 2]) / 2 - value[1]) ** 2).sum() / z.sum() ** 2
        out.append({"witness": float(abs(value[0]) + value[1]), "se": float(math.sqrt((1 - value[0] ** 2) / x.sum() + spread))})
    return out


def test(plan: dict, data: list[dict], jobs: list[int], triples: list[int], link: int, draws: int = 5000, seed: int = 0) -> dict:
    """Effect of the turn of A on the share of B1 = B2 along 90 degrees"""
    rng, out = np.random.default_rng(seed), {}
    effects = {q: np.zeros((draws + 1, len(triples))) for q in QUESTIONS}
    for d, j in zip(data, jobs):
        cells = np.array(plan["cells"][j])
        for i, g in enumerate(triples):
            m = np.nonzero((cells[:, g, :2] == (link, 1)).all(1))[0]
            sign = np.tile(np.where(cells[m, g, 2] == 1, 1.0, -1.0), (draws + 1, 1))
            sign[1:] = rng.permuted(sign[1:], axis=1)                                         # draw 0 is the real order; the same reshuffles for both questions
            for q in QUESTIONS:
                n = pairs_only(d[q])[m, g]
                y = n @ EQUAL / n.sum(1)
                effects[q][:, i] += sign @ (y - y.mean()) / len(m) / len(jobs)
    for q, e in effects.items():
        z = np.stack([(e ** 2).sum(1), e.mean(1)], 1)
        sd = z.std(0)
        one = (z - z.mean(0)) / np.where(sd > 1e-15, sd, np.inf)
        largest = np.maximum(one[:, 0], np.abs(one[:, 1]))
        out[q] = {"p": float(min(1, 2 * (largest >= largest[0]).mean())), "effect": [float(e[0].mean()), float(sd[1])], "triples": [[float(v), float(u)] for v, u in zip(e[0], e.std(0))]}
    return out


def table(plan: dict, data: list[dict], jobs: list[int], triples: list[int], kinds=CELLS) -> list[dict]:
    """What a law has to explain: for every cell the counts of all results, the share of B1 = B2 with its standard error (scatter of the slots), and the same sorted by the result of A"""
    cells, out = np.concatenate([np.array(plan["cells"][j]) for j in jobs]), []
    for cell in kinds:
        row = {"linked": cell[0], "direction_B": 90 * cell[1], "turn_A": 90 * cell[2]}
        for q in QUESTIONS:
            n = np.concatenate([np.concatenate([d[q] for d in data])[(cells[:, g] == cell).all(1), g] for g in triples])
            v = pairs_only(n)
            share = (v[:, 0] + v[:, 3]) / v.sum(1)
            row[q] = {"counts": n.sum(0).tolist(), "equal": [float(share.mean()), float(share.std(ddof=1) / math.sqrt(len(share)))]}
        n = np.array(row["read"]["counts"]).reshape(2, 4)
        row["equal_if_A"] = [float((v[0] + v[3]) / v.sum()) if v.sum() else None for v in n]
        out.append(row)
    return out


def analyse(plan: dict, data: list[dict], jobs: list[int], draws: int = 5000) -> dict:
    if planning.digest(plan) != plan["sha256"]:
        raise ValueError("the plan was changed after it had been made")
    w = linked(plan, data, jobs)
    good = [g for g, x in enumerate(w) if x["witness"] - 3 * x["se"] > 1.5]
    out = {"link": w, "linked": good, "runs_per_triple": int(sum(d[q][:, 0].sum() for d in data for q in QUESTIONS))}
    if len(good) < 2:
        return {**out, "verdict": "no linked triples"}
    out["with a link"], out["without a link"], out["table"] = test(plan, data, jobs, good, 1, draws), test(plan, data, jobs, good, 0, draws, 1), table(plan, data, jobs, good)
    heard, control = ({q for q in QUESTIONS if out[k][q]["p"] < ALPHA} for k in ("with a link", "without a link"))
    out["verdict"] = "nothing" if not heard else "crosstalk" if control else "turn" if "not read" in heard else "read"
    return out


TEXT = {"nothing": "Совпадение Б1 и Б2 НЕ зависит от того, что делают с А, пока ответы А не известны.",
        "crosstalk": "Совпадение Б1 и Б2 меняется, но сигнал есть и у троек без связи: это помеха чипа.",
        "turn": "Совпадение Б1 и Б2 меняется от одного поворота А, без связи этого нет. НЕОБЪЯСНЁННЫЙ СИГНАЛ, ещё не открытие: повторить на других кубитах и другой машине.",
        "read": "Совпадение Б1 и Б2 меняется, если А повернуть и прочитать, без связи этого нет. НЕОБЪЯСНЁННЫЙ СИГНАЛ, ещё не открытие: сначала проверить ошибки чтения, зависящие от ответа А, потом повторить на другой машине.",
        "no linked triples": "Связь троек не подтверждена, проверка невозможна."}


def report(plan: dict, r: dict) -> str:
    L = [f"Опыт {plan['name']} на {plan['device']}: повторов на тройку {r['runs_per_triple']}.", "", TEXT[r["verdict"]], "", f"Общая связь всех трёх частиц подтверждена у {len(r['linked'])} троек из {len(plan['paths'])} (число больше 1,5):"]
    L += [f"  Б1 {p[0]} – А {p[2]} – Б2 {p[4]}: {w['witness']:.3f} ± {w['se']:.3f}" + ("" if g in r["linked"] else "   НЕ зачтена") for g, (p, w) in enumerate(zip(plan["paths"], r["link"]))]
    if "table" in r:
        rows = {(i["linked"], i["turn_A"]): i for i in r["table"] if i["direction_B"] == 90}
        L += ["", "Как часто Б1 = Б2 при чтении под 90°, %:", f"  {'':<34}{'А не читали':<18}{'А прочитали':<18}{'только А = 0':<15}только А = 1"]
        for e, name in ((1, "связаны"), (0, "не связаны")):
            for t, what in ((0, "А не повернули"), (90, "А повернули на 90°")):
                i = rows[e, t]
                sort = [f"{100 * v:.2f}" if v is not None else "—" for v in i["equal_if_A"]]
                L.append(f"  {name + ', ' + what:<34}" + "".join(f"{100 * i[q]['equal'][0]:.3f} ± {100 * i[q]['equal'][1]:.3f}".ljust(18) for q in QUESTIONS) + f"{sort[0]:<15}{sort[1]}")
        L += ["", f"Меняет ли поворот А долю Б1 = Б2 (порог p < {ALPHA}):"]
        for key, name in (("with a link", "связаны"), ("without a link", "не связаны (контроль)")):
            L += [f"  {name}, А {'не читали' if q == 'not read' else 'прочитали'}: {100 * r[key][q]['effect'][0]:+.3f} ± {100 * r[key][q]['effect'][1]:.3f} %, p = {r[key][q]['p']:.3g}" for q in QUESTIONS]
    return "\n".join(L)


# ====================================================================== simulation
def exact(plan: dict, device=None) -> np.ndarray:
    """P(A, B1, B2) [triple, linked, direction, turn, A, B1, B2] of the real circuit with one repetition and the gate and reading errors of a processor model; the waiting is not modelled"""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel

    noise = NoiseModel.from_backend(device) if device else None
    sim, circuits = AerSimulator(method="density_matrix", noise_model=noise), []
    errors = {e["gate_qubits"][0][0]: np.array(e["probabilities"]) for e in noise.to_dict()["errors"] if e["type"] == "roerror"} if noise else {}
    for p in plan["paths"]:
        c, par = build({"paths": [p]}, max(p) + 1, None, 1, measure=False)
        c.save_probabilities([p[2], p[0], p[4]], label="p")
        circuits += [c.assign_parameters(dict(zip(par, phases(*k)))) for k in np.ndindex(2, 2, 2)]
    r = sim.run(circuits, shots=1).result()
    if not r.success:
        raise SystemExit(r.status)
    p = np.array([r.data(k)["p"].reshape(2, 2, 2).transpose(2, 1, 0) for k in range(len(circuits))]).reshape(len(plan["paths"]), 2, 2, 2, 2, 2, 2)
    return np.stack([np.einsum("...xyz,xu,yv,zw->...uvw", v, *(errors.get(q, np.eye(2)) for q in (path[2], path[0], path[4]))) for v, path in zip(p, plan["paths"])])


def draw(plan: dict, prob: np.ndarray, job: int, rng, effect: str = "none", size: float = 0.0, n: int | None = None) -> dict:
    """``n``: repetitions of a slot for each question. ``effect``: B1 = B2 becomes more frequent by ``size`` when A is turned to 90 degrees: 'turn' with a link, 'read' with a link and only if A is read, 'crosstalk' with or without a link."""
    cells, n = np.array(plan["cells"][job]), n or int(reading().sum()) * plan["rounds"]
    e, d, t = np.moveaxis(cells, -1, 0)
    p = prob[np.arange(cells.shape[1]), e, d, t].reshape(*cells.shape[:2], 8)
    e = np.isin(e, (1, 2))                                                                     # 2: a second kind of link, used on IQM
    equal, out = np.tile(EQUAL > 0, 2), {}
    for q in QUESTIONS:
        on = {"none": 0 * t, "turn": e * t, "read": e * t * (q == "read"), "crosstalk": t}[effect]
        share = p[..., equal].sum(-1, keepdims=True)
        more = np.minimum(size * on[..., None], 1 - share)
        x = p * np.where(equal, 1 + more / np.maximum(share, 1e-12), 1 - more / np.maximum(1 - share, 1e-12))
        x = rng.multinomial(n, x / x.sum(-1, keepdims=True))
        out[q] = x if q == "read" else pairs_only(x)
    return out


# ====================================================================== commands
def files(name: str):
    folder, plan = program.load(name)
    if plan.get("kind_of_plan") != "trio":
        raise SystemExit("Это план другого опыта.")
    f = folder / "jobs.json"
    return folder, plan, json.loads(f.read_text()) if f.exists() else {}


def cmd_plan(a) -> None:
    if (program.ROOT / a.name).exists():
        raise SystemExit("Опыт с таким именем уже есть. Выберите другое имя.")
    backend, paths, _ = keyed.choose(a.device, a.triples)
    circuit, _ = build({"paths": paths}, backend.num_qubits, backend.target)
    slot = circuit.estimate_duration(backend.target, unit="s") + PAUSE
    rounds = int((a.seconds / a.jobs - OVERHEAD) / slot / SLOTS)
    if rounds < 10:
        raise SystemExit("Слишком мало времени.")
    plan = make(a.name, a.device, paths, a.jobs, rounds, a.seed if a.seed is not None else secrets.randbits(63))
    plan["job_seconds"] = rounds * slot * SLOTS + OVERHEAD
    plan["sha256"] = planning.digest(plan)
    keyed.store(plan)
    print(f"План {a.name}: {len(paths)} троек Б1–А–Б2: " + ", ".join(f"{p[0]}–{p[2]}–{p[4]}" for p in paths))
    print(f"Заданий {a.jobs}: {SLOTS} промежутков по {1e6 * slot:.0f} мкс × {rounds} кругов × {REPEATS} повторов; процессор {a.jobs * plan['job_seconds']:.0f} с.")
    print(f"Повторов на тройку: {a.jobs * SLOTS * rounds * REPEATS}. SHA-256 плана: {plan['sha256']}")


def cmd_simulate(a) -> None:
    _, plan, _ = files(a.name)
    prob, rng, jobs = exact(plan, program.fake_device(plan["device"]) if plan["device"].startswith("fake_") else None), np.random.default_rng(a.seed), list(range(plan["jobs"]))
    print(f"СИМУЛЯТОР, искусственный эффект: {a.test}, {100 * a.size:g} %. Это проверка программы, не результат опыта.\n")
    print(report(plan, analyse(plan, [draw(plan, prob, j, rng, a.test, a.size) for j in jobs], jobs)))


def cmd_submit(a) -> None:
    from qiskit_ibm_runtime import SamplerV2

    folder, plan, sent = files(a.name)
    if plan["device"].startswith("fake_"):
        raise SystemExit("Это план для симулятора, отправлять его некуда.")
    keys = [str(j) for j in range(plan["jobs"]) if str(j) not in sent][:a.jobs]
    if not keys:
        raise SystemExit("Уже отправлено.")
    s = keyed.allowed(plan["job_seconds"] * len(keys), len(keys), plan["device"])
    backend = s.backend(plan["device"])
    circuit, par = build(plan, backend.num_qubits, backend.target)
    for k in keys:
        sampler = SamplerV2(mode=backend)
        o = sampler.options
        o.execution.rep_delay, o.execution.init_qubits, o.dynamical_decoupling.enable = PAUSE, False, False
        o.twirling.enable_gates = o.twirling.enable_measure = False
        o.max_execution_time = math.ceil(plan["job_seconds"] * 1.1) + 3
        values_of_job = keyed.bind(circuit, par, values(plan, int(k)))
        journal.before_sending(folder, k, backend, circuit, values_of_job, keyed.settings(o), plan["rounds"])
        job = sampler.run([(circuit, values_of_job, plan["rounds"])])
        sent[k] = {"id": job.job_id()}
        (folder / "jobs.json").write_text(json.dumps(sent, indent=1))
        journal.write(folder, "sent", job=k)
        print(f"задание {k}: отправлено")


def cmd_fetch(a) -> None:
    folder, plan, sent = files(a.name)
    s = program.service()
    for k, r in sent.items():
        if "used" in r or "failed" in r:
            continue
        job = s.job(r["id"])
        state = str(job.status())
        print(f"задание {k}: {state}")
        if state in ("ERROR", "CANCELLED"):
            r["failed"] = state
            journal.write(folder, "failed", job=k, state=state)
        elif state == "DONE":
            answer = job.result()
            np.savez_compressed(folder / f"raw_{k}.npz", b=answer[0].data.b.array, a=answer[0].data.a.array)
            t = program.timing(job, answer, SLOTS * plan["rounds"])
            r.update(t, used=job.usage())
            print(f"   сохранено, использовано {r['used']:.0f} с")
            journal.received(folder, k, job, [f"raw_{k}.npz"], timing=t, used=r["used"])
        (folder / "jobs.json").write_text(json.dumps(sent, indent=1))


def records(folder: Path, plan: dict, jobs: list[int]) -> list[dict]:
    return [reduce(**dict(np.load(folder / f"raw_{j}.npz")), triples=len(plan["paths"])) for j in jobs]


def cmd_analyse(a) -> None:
    folder, plan, sent = files(a.name)
    state = [sent.get(str(j), {}) for j in range(plan["jobs"])]
    if not all("used" in r or "failed" in r for r in state) or not any("used" in r for r in state):
        raise SystemExit("Итог считается один раз, когда готовы все задания.")
    jobs = [j for j, r in enumerate(state) if "used" in r]
    r = analyse(plan, records(folder, plan, jobs), jobs)
    (folder / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    (folder / "result.txt").write_text(report(plan, r), encoding="utf-8")
    journal.write(folder, "result", ["result.json", "result.txt"], jobs=jobs)
    print(report(plan, r))


def cmd_again(a) -> None:
    """The result once more from published records; needs only numpy"""
    folder = Path(a.name)
    plan, old = (json.loads((folder / f).read_text(encoding="utf-8")) for f in ("plan.json", "result.json"))
    jobs = [j for j in range(plan["jobs"]) if (folder / f"raw_{j}.npz").exists()]
    r = analyse(plan, records(folder, plan, jobs), jobs)
    same = r["verdict"] == old["verdict"] and all(math.isclose(r[k][q]["p"], old[k][q]["p"], abs_tol=0.002) for k in ("with a link", "without a link") if k in old for q in QUESTIONS)
    print(report(plan, r) + ("\n\nПересчёт совпал с опубликованным итогом." if same else "\n\nПересчёт НЕ совпал с опубликованным итогом."))
    raise SystemExit(not same)


def main() -> None:
    p = argparse.ArgumentParser(prog="holo_quant.qhkc_ibm.trio", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="command", required=True)
    q = s.add_parser("plan")
    q.add_argument("name")
    q.add_argument("--device", required=True)
    q.add_argument("--triples", type=int, default=14)
    q.add_argument("--jobs", type=int, default=3)
    q.add_argument("--seconds", type=float, default=150, help="время процессора на весь опыт")
    q.add_argument("--seed", type=int)
    q.set_defaults(run=cmd_plan)
    q = s.add_parser("simulate")
    q.add_argument("name")
    q.add_argument("--test", choices=("none", "turn", "read", "crosstalk"), default="none")
    q.add_argument("--size", type=float, default=0.002)
    q.add_argument("--seed", type=int, default=1)
    q.set_defaults(run=cmd_simulate)
    q = s.add_parser("submit")
    q.add_argument("name")
    q.add_argument("--jobs", type=int, default=1, help="сколько следующих заданий отправить")
    q.set_defaults(run=cmd_submit)
    for name, f in (("fetch", cmd_fetch), ("analyse", cmd_analyse), ("again", cmd_again)):
        q = s.add_parser(name)
        q.add_argument("name")
        q.set_defaults(run=f)
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a.run(a)


if __name__ == "__main__":
    main()
