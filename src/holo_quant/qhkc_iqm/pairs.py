"""Separate pairs born in a turned position on a processor of IQM (Garnet): do B1 and B2 stand up when A1 and A2 are turned? The owner's idea.

    python -m holo_quant.qhkc_iqm.pairs plan NAME [--shots N --jobs J] | simulate NAME [--test stand] | submit NAME | fetch NAME | close NAME | analyse NAME | again FOLDER

A and B of a pair are linked, sqrt 0.75 |00> + sqrt 0.25 |11> (link 87 %), and right after that both are turned to the position of birth, 0 or 90 degrees, one for all pairs of a circuit. So it is known
in advance where a B that has "stood up" would point. The pairs stay separate and do not touch. Then all A are turned at the same moment to 0, 30, 60 or 90 degrees, and all B are read at the same
moment, along 0 or 90 degrees. The results of A are not used to look for the signal.

    early    B is read first, A is turned afterwards          same    A is turned and B is read at once
    hold 1   A stays turned for 1 us before B is read         hold 4  the same for 4 us
    read     as "same", and A is read at the same moment as B; this proves the link as well

Circuits without a link get the same pulses. Their B stand in the position of birth for certain: they are the control and also show what success would look like.

Rules, fixed before any run. A pair counts if |E(along the birth)| + |E(across)| > 1 by three standard errors, which is impossible without entanglement. The question: do B alone or B1 and B2 together
depend on the angle of A? Statistics, for every moment of reading and for all of them together:

    follow          B goes to the angle of A (and B1, B2 together)
    repeat          B makes the same turn as A, starting from the position of birth (and together)
    any             B, or the agreement of B1 and B2, depends on the angle in any way, on average and for every pair or couple by itself
    clumps          neighbouring runs become alike, B alone or the agreement
    shift           B or the agreement follows the angle of A in one of the 10 circuits before or after

Reference: the angles are reshuffled among the circuits of the same kind of the same job, as the plan itself did. All statistics are standardised, the largest gives ONE p for everything; a signal is
p < 0.01. It is crosstalk if the circuits without a link give a signal too. The sum of all results of a kind may differ from the ideal numbers because of errors of the chip: this is not a signal.

Assumed, not confirmed by IQM: runs of a circuit come in the order of time, and circuits are executed in the order in which they were sent. Only "clumps" and "shift" need it.
"""
from __future__ import annotations

import argparse
import json
import math
import secrets
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np

from ..qhkc_ibm import journal, plan as planning
from . import trio

KIND, ALPHA, FAR = "separate pairs on IQM, born in a position", 0.01, 10
SOURCE = (0.0, 60.0)                                                                           # without a link; sqrt 0.75 |0> + sqrt 0.25 |1>
ANGLES, WHEN = (0, 30, 60, 90), ("early", "same", "hold 1", "hold 4", "read")
WAIT = {"hold 1": 1e-6, "hold 4": 4e-6}
STRATA = np.array(list(product((0, 1), (0, 90), (0, 90), range(len(WHEN)))))                   # link, position of birth, direction of B, moment
REPEAT = (1, 2)                                                                               # circuits of a cell in a job: without a link, with it
CELLS = np.array([(*s, a) for s in STRATA.tolist() for a in ANGLES for _ in range(REPEAT[s[0]])])
CIRCUITS = len(CELLS)


# ====================================================================== plan
def choose(edges, cost: dict, wanted: int) -> list[list[int]]:
    """As many pairs A - B as possible, not touching one another; of these the ones with the smallest errors. B gets the better qubit."""
    near: dict = {}
    for a, b in edges:
        near.setdefault(a, set()).add(b)
        near.setdefault(b, set()).add(a)
    price = {tuple(e): sum(cost.get(q, 1.0) for q in e) for e in edges}
    best: tuple = (0, 0.0, [])

    def go(taken: list, free: list, total: float) -> None:
        nonlocal best
        if (len(taken), -total) > (best[0], -best[1]):
            best = (len(taken), total, taken)
        if len(taken) == wanted:
            return
        for i, p in enumerate(free):
            around = near[p[0]] | near[p[1]]
            go(taken + [p], [r for r in free[i + 1:] if not around & set(r)], total + price[p])

    go([], sorted(price, key=price.get), 0.0)
    return [sorted(map(int, p), key=lambda q: -cost.get(q, 1.0)) for p in best[2]]


def make(name: str, device: str, pairs, jobs: int, shots: int, seed: int) -> dict:
    """cells[job][circuit in the order of execution] = [link, position of birth, direction of B, moment, angle of A]"""
    rng = np.random.default_rng(seed)
    body = {"name": name, "device": device, "kind_of_plan": KIND, "pairs": [list(map(int, p)) for p in pairs], "jobs": jobs, "shots": shots, "seed": seed, "cells": [CELLS[rng.permutation(CIRCUITS)].tolist() for _ in range(jobs)]}
    return {**body, "sha256": planning.digest(body)}


# ====================================================================== circuits in the native gates r and cz
def build(pairs, cell, qubits: int, measure: bool = True):
    """Bits: B of all pairs, then A of all pairs if it is read"""
    from qiskit import QuantumCircuit

    link, birth, direction, when, angle = cell
    when, n, used = WHEN[when], len(pairs), [q for p in pairs for q in p]
    c = QuantumCircuit(qubits, n * (1 + (when == "read")))

    def prepare(q, degrees):
        for phase in trio.pulses(degrees):
            c.r(math.pi / 4, phase, q)

    def turn(q, degrees):
        """Brings the axis at this angle to z: the way back of ``prepare``"""
        for phase in reversed(trio.pulses(degrees)):
            c.r(math.pi / 4, phase + math.pi, q)

    for a, _ in pairs:
        prepare(a, SOURCE[link])
    for _, b in pairs:
        c.r(math.pi / 2, -math.pi / 2, b)
    c.barrier(used)
    for a, b in pairs:
        c.cz(a, b)
    c.barrier(used)
    for _, b in pairs:
        c.r(math.pi / 2, math.pi / 2, b)
    c.barrier(used)
    for q in used:                                                                            # born: both particles of every pair get the same turn
        prepare(q, birth)
    c.barrier(used)
    if when != "early":
        for a, _ in pairs:
            turn(a, angle)
        c.barrier(used)
    if when in WAIT:                                                                          # A stays turned; two half turns of B keep its direction while it waits
        for part in (1, 2, 1):
            for q in used:
                c.delay(part * WAIT[when] / 4, q, unit="s")
            c.barrier(used)
            if part == 2 or c.count_ops().get("delay", 0) == len(used):
                for _, b in pairs:
                    c.r(math.pi, math.pi / 2, b)
                c.barrier(used)
    for _, b in pairs:
        turn(b, direction)
    c.barrier(used)
    if measure:
        for g, (_, b) in enumerate(pairs):
            c.measure(b, g)
        if when == "read":
            for g, (a, _) in enumerate(pairs):
                c.measure(a, n + g)
    if when == "early":
        c.barrier(used)
        for a, _ in pairs:
            turn(a, angle)
    return c


def circuits(plan: dict, job: int, qubits: int) -> list:
    return [build(plan["pairs"], cell, qubits) for cell in plan["cells"][job]]


# ====================================================================== records
def pack(plan: dict, job: int, memories: list[list[str]]) -> dict:
    """b [circuit, run, byte], a [circuit in which A is read, run, byte]"""
    n, read, a, b = len(plan["pairs"]), WHEN.index("read"), [], []
    for cell, m in zip(plan["cells"][job], memories):
        x = trio.bits(m, n * (1 + (cell[3] == read)))
        b.append(np.packbits(x[:, :n], axis=-1))
        if cell[3] == read:
            a.append(np.packbits(x[:, n:], axis=-1))
    return {"b": np.array(b), "a": np.array(a)}


def signs(x: np.ndarray, n: int) -> np.ndarray:
    """+1 for a result 0, -1 for 1"""
    return 1 - 2 * np.unpackbits(x, axis=-1, count=n).astype(np.float32)


def features(z: np.ndarray, first, second) -> dict:
    """z [circuit, run, pair] -> [circuit, pair] or [circuit, couple]"""
    out = {}
    for name, v in (("one", z), ("two", z[..., first] * z[..., second])):
        out[name] = v.mean(1)
        v = v - out[name][:, None]
        out["clumps " + name] = (v[:, 1:] * v[:, :-1]).mean(1)
    return out


# ====================================================================== analysis
def linked(plan: dict, raws: list[dict], jobs: list[int]) -> list[dict]:
    n, along, across = len(plan["pairs"]), [], []
    for raw, j in zip(raws, jobs):
        cells = np.array(plan["cells"][j])
        m = cells[:, 3] == WHEN.index("read")
        link, birth, direction, _, angle = cells[m].T
        e = signs(raw["a"], n) * signs(raw["b"][m], n)
        for use, out in ((birth == direction, along), (birth != direction, across)):
            out.append(e[(link == 1) & (angle == direction) & use].reshape(-1, n))
    e = [np.concatenate(v) for v in (along, across)]
    mean = [v.mean(0) for v in e]
    return [{"witness": float(abs(mean[0][g]) + abs(mean[1][g])), "se": float(math.sqrt(sum((1 - m[g] ** 2) / len(v) for m, v in zip(mean, e))))} for g in range(n)]


def cosine(degrees):
    return np.cos(np.radians(degrees))


NAMES = ("follow one", "follow two", "repeat one", "repeat two", "any one", "any two", "each one", "each two", "clumps one", "clumps two")


def test(plan: dict, raws: list[dict], jobs: list[int], pairs: list[int], link: int, draws: int = 5000, seed: int = 0) -> dict:
    """One p for all statistics; the real order of the angles is standardised together with the draws, which keeps the test exact"""
    rng, first, second = np.random.default_rng(seed), *np.array(list(combinations(range(len(pairs)), 2))).T
    step, cells = np.array(ANGLES), [np.array(plan["cells"][j]) for j in jobs]
    data = [features(signs(raw["b"], len(plan["pairs"]))[..., pairs], first, second) for raw in raws]
    label = [np.tile(np.searchsorted(step, c[:, 4]), (draws + 1, 1)) for c in cells]           # [draw, circuit]; draw 0 is the real order
    centred, table = [{k: np.zeros(v.shape) for k, v in d.items()} for d in data], np.zeros((draws + 1, len(WHEN), len(NAMES)))
    for s in STRATA[STRATA[:, 0] == link]:
        total = {k: 0.0 for k in data[0]}
        for c, d, lab, mid in zip(cells, data, label, centred):
            m = np.nonzero((c[:, :4] == s).all(1))[0]
            lab[1:, m] = rng.permuted(lab[1:, m], axis=1)
            one = (lab[:, m, None] == np.arange(4)).astype(float)
            for k, v in d.items():
                mid[k][m] = v[m] - v[m].mean(0)
                total[k] = total[k] + np.einsum("dca,cf->daf", one, mid[k][m])                # [draw, angle, pair or couple]
        birth, direction, when = s[1:]
        mean = {k: v.mean(-1) for k, v in total.items()}
        follow, repeat = cosine(step - direction), cosine(birth - step - direction)
        table[:, when] += np.stack([mean["one"] @ follow, mean["two"] @ follow ** 2, mean["one"] @ repeat, mean["two"] @ repeat ** 2, *((mean[k] ** 2).sum(-1) for k in ("one", "two")),
                                    *((total[k] ** 2).sum((1, 2)) for k in ("one", "two")), *((mean[k] ** 2).sum(-1) for k in ("clumps one", "clumps two"))], -1)
    shift = np.zeros((draws + 1, 2 * FAR, 2))
    for c, mid, lab in zip(cells, centred, label):
        use = c[:, 0] == link
        for i, k in enumerate(k for k in range(-FAR, FAR + 1) if k):                           # B in circuit m, A in circuit m + k
            m = np.arange(max(0, -k), len(c) - max(0, k))
            m = m[use[m] & use[m + k]]
            x = cosine(step[lab[:, m + k]] - c[m, 2])
            shift[:, i, 0] += x @ mid["one"][m].mean(1)
            shift[:, i, 1] += x ** 2 @ mid["two"][m].mean(1)
    every = np.concatenate([table, table.sum(1, keepdims=True)], 1)
    every[..., 4:] = np.cbrt(every[..., 4:])                                                  # sums of squares: the cube root is nearly normal
    every = np.concatenate([every.reshape(draws + 1, -1), shift.reshape(draws + 1, -1)], 1)
    sd = every.std(0)
    z = (every - every.mean(0)) / np.where(sd > 1e-12, sd, np.inf)
    line = np.array([n < 4 for _ in range(len(WHEN) + 1) for n in range(len(NAMES))] + [True] * 4 * FAR)
    z = np.where(line, np.abs(z), z)
    largest, places = z.max(1), [[w, n] for w in (*WHEN, "all") for n in NAMES] + [["shift", f"{k:+d} {n}"] for k in range(-FAR, FAR + 1) if k for n in ("one", "two")]
    best = np.argsort(-z[0])[:3]
    return {"p": float((largest >= largest[0]).mean()), "strongest": [{"moment": places[i][0], "what": places[i][1], "z": float(z[0, i])} for i in best]}


def table(plan: dict, raws: list[dict], jobs: list[int], pairs: list[int]) -> list[dict]:
    """Shares of B = 0 and of B1 = B2 with standard errors from the scatter of the circuits, by link, moment, B along the birth or across it, and how far the angle of A is from the direction of B"""
    first, second = np.array(list(combinations(range(len(pairs)), 2))).T
    cells = np.concatenate([plan["cells"][j] for j in jobs])
    d = [features(signs(raw["b"], len(plan["pairs"]))[..., pairs], first, second) for raw in raws]
    share = [(1 + np.concatenate([x[k].mean(1) for x in d])) / 2 for k in ("one", "two")]
    away, along, out = np.abs(cells[:, 4] - cells[:, 2]), cells[:, 1] == cells[:, 2], []
    number = lambda v: [float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))]              # noqa: E731
    for link, w, line, far in product((0, 1), (*range(len(WHEN)), None), (True, False), ANGLES):
        m = (cells[:, 0] == link) & (along == line) & (away == far) & (True if w is None else cells[:, 3] == w)
        out.append({"link": link, "moment": "all" if w is None else WHEN[w], "along": line, "A_away": far, "zero": number(share[0][m]), "equal": number(share[1][m])})
    return out


def analyse(plan: dict, raws: list[dict], jobs: list[int], draws: int = 5000) -> dict:
    if planning.digest(plan) != plan["sha256"]:
        raise ValueError("the plan was changed after it had been made")
    w = linked(plan, raws, jobs)
    good = [g for g, x in enumerate(w) if x["witness"] - 3 * x["se"] > 1]
    out = {"link": w, "linked": good, "runs_per_pair": len(jobs) * CIRCUITS * plan["shots"]}
    if len(good) < 2:
        return {**out, "verdict": "no linked pairs"}
    out["table"] = table(plan, raws, jobs, good)
    out["with a link"], out["without a link"] = (test(plan, raws, jobs, good, link, draws, link) for link in (1, 0))
    heard, control = (out[k]["p"] < ALPHA for k in ("with a link", "without a link"))
    return {**out, "verdict": "nothing" if not heard else "crosstalk" if control else "signal"}


TEXT = {"nothing": "Б1 и Б2 НЕ замечают поворота А1 и А2: ни порознь, ни вместе, ни при одном угле и ни в один момент.",
        "crosstalk": "Б откликаются на поворот А, но и у частиц без связи отклик есть: это помеха чипа.",
        "signal": "Б откликаются на поворот А, без связи отклика нет. НЕОБЪЯСНЁННЫЙ СИГНАЛ, ещё не открытие: повторить на других парах и другой машине.",
        "no linked pairs": "Связь не подтверждена, проверка невозможна."}
MOMENT = {"early": "Б прочитана ДО поворота А", "same": "сразу после поворота", "hold 1": "А держали 1 мкс", "hold 4": "А держали 4 мкс", "read": "А и Б прочитаны вместе", "all": "все моменты"}
WHAT = {"follow": "Б идёт к углу А", "repeat": "Б повторяет поворот А", "any": "зависимость от угла", "each": "зависимость от угла у отдельных пар", "clumps": "слипание соседних запусков"}


def report(plan: dict, r: dict) -> str:
    L = [f"Опыт {plan['name']} на {plan['device']}: запусков {r['runs_per_pair']}.", "", TEXT[r["verdict"]], "", f"Связь подтверждена у {len(r['linked'])} пар из {len(plan['pairs'])} (число больше 1):"]
    L += [f"  А QB{a + 1} – Б QB{b + 1}: {w['witness']:.3f} ± {w['se']:.3f}" + ("" if g in r["linked"] else "   НЕ зачтена") for g, ((a, b), w) in enumerate(zip(plan["pairs"], r["link"]))]
    if "table" not in r:
        return "\n".join(L)
    rows = {(i["link"], i["moment"], i["along"], i["A_away"]): i for i in r["table"]}
    cell = lambda key, k: f"{100 * rows[key][k][0]:.2f} ± {100 * rows[key][k][1]:.2f}".ljust(17)      # noqa: E731
    for line, title, off, on in ((True, "Б читают ВДОЛЬ положения рождения", "А мимо", "А туда же"), (False, "Б читают ПОПЕРЁК положения рождения", "А не трогали", "А повернули туда")):
        L += ["", f"{title}, %:", f"  {'':<28}{'Б даёт 0:':<34}{'Б1 = Б2:'}", f"  {'':<28}{off:<17}{on:<17}{off:<17}{on}"]
        L.append(f"  {'ОБРАЗЕЦ, Б точно стоит там':<28}" + "".join(" " * 17 + cell((0, "all", True, 0), k) for k in ("zero", "equal")))
        L += [f"  {MOMENT[w]:<28}" + "".join(cell((1, w, line, far), k) for k in ("zero", "equal") for far in (90, 0)) for w in MOMENT]
    L += ["", "Б1 = Б2 по углу между А и направлением чтения Б, все моменты, %:", f"  {'':<28}" + "".join(f"{f'{far}°':<17}" for far in ANGLES)]
    L += [f"  {name:<28}" + "".join(cell((link, "all", line, far), "equal") for far in ANGLES) for link, line, name in ((1, True, "связаны, вдоль рождения"), (1, False, "связаны, поперёк"), (0, True, "без связи, вдоль"), (0, False, "без связи, поперёк"))]
    L += ["", f"Зависят ли Б от угла А (порог p < {ALPHA}, одно число на все проверки):"]
    for key, name in (("with a link", "со связью"), ("without a link", "без связи (контроль)")):
        s = r[key]["strongest"][0]
        kind, who = s["what"].split()
        place = f"сдвиг на {kind} схем" if s["moment"] == "shift" else f"{WHAT[kind]}, {MOMENT[s['moment']]}"
        L.append(f"  {name}: p = {r[key]['p']:.3g}; самое заметное: {place}, {'Б порознь' if who == 'one' else 'Б1 и Б2 вместе'}, {s['z']:.1f} σ")
    return "\n".join(L)


# ====================================================================== simulation
def exact(plan: dict) -> np.ndarray:
    """P(A, B) [pair, link, birth / 90, direction / 90, angle, A, B] with the errors of IQM's own model of Garnet, which knows nothing of the waiting"""
    from iqm.qiskit_iqm import IQMFakeGarnet
    from qiskit_aer import AerSimulator

    noise, batch = IQMFakeGarnet().noise_model, []
    errors = {e["gate_qubits"][0][0]: np.array(e["probabilities"]) for e in noise.to_dict()["errors"] if e["type"] == "roerror"}
    for a, b in plan["pairs"]:
        for link, birth, direction, angle in product((0, 1), (0, 90), (0, 90), ANGLES):
            c = build([(a, b)], (link, birth, direction, 1, angle), max(a, b) + 1, measure=False)
            c.save_probabilities([a, b], label="p")
            batch.append(c)
    r = AerSimulator(method="density_matrix", noise_model=noise).run(batch, shots=1).result()
    if not r.success:
        raise SystemExit(r.status)
    v = np.array([r.data(k)["p"].reshape(2, 2).T for k in range(len(batch))]).reshape(len(plan["pairs"]), 2, 2, 2, 4, 2, 2)
    return np.stack([np.einsum("...xy,xu,yv->...uv", x, errors.get(a, np.eye(2)), errors.get(b, np.eye(2))) for x, (a, b) in zip(v, plan["pairs"])])


def draw(plan: dict, prob: np.ndarray, job: int, rng, effect: str = "none", size: float = 0.0) -> dict:
    """Records as the machine returns them. Artificial effects in a share ``size`` of the runs, only with a link unless it is crosstalk:
    stand / crosstalk    B stands up at the angle of A
    line                 all B lie down along the line of A with one common end, which is random every time: B alone shows nothing
    early                as stand, only if B is read before the turn        ahead    as stand, at the angle of A in the NEXT circuit
    clumps               B repeats its result of the run before if A is turned to the direction of B"""
    n, shots, cells, a, b = len(plan["pairs"]), plan["shots"], np.array(plan["cells"][job]), [], []
    for i, (link, birth, direction, when, angle) in enumerate(cells):
        p = prob[:, link, birth // 90, direction // 90, ANGLES.index(angle)].reshape(n, 4)
        v = np.minimum((rng.random((shots, n, 1)) > p.cumsum(-1)[None]).sum(-1), 3)
        x, y = v >> 1, v & 1
        goal = cells[min(i + 1, len(cells) - 1), 4] if effect == "ahead" else angle
        on = effect != "none" and (link == 1 or effect == "crosstalk") and (effect != "early" or WHEN[when] == "early")
        hit, up = rng.random((shots, n)) < size * on, (1 + cosine(goal - direction)) / 2
        if effect == "line":
            up = np.where(rng.random((shots, 1)) < 0.5, up, 1 - up)
        if effect == "clumps":
            for k in range(1, shots if on and angle == direction else 0):
                y[k] = np.where(hit[k], y[k - 1], y[k])
        else:
            y = np.where(hit, rng.random((shots, n)) >= up, y)
        b.append(np.packbits(y.astype(np.uint8), axis=-1))
        if WHEN[when] == "read":
            a.append(np.packbits(x.astype(np.uint8), axis=-1))
    return {"b": np.array(b), "a": np.array(a)}


# ====================================================================== commands
def files(name: str):
    folder, plan, sent = trio.files(name)
    if plan["kind_of_plan"] != KIND:
        raise SystemExit("Это план другого опыта.")
    return folder, plan, sent


def cmd_plan(a) -> None:
    folder = trio.ROOT / a.name
    if folder.exists():
        raise SystemExit("Опыт с таким именем уже есть. Выберите другое имя.")
    edges, cost = trio.chip(a.device)
    plan = make(a.name, a.device, choose(edges, cost, a.pairs), a.jobs, a.shots, a.seed if a.seed is not None else secrets.randbits(63))
    folder.mkdir(parents=True)
    (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    journal.write(folder, "plan", ["plan.json"], sha256_of_plan=plan["sha256"], device=plan["device"])
    n, seconds = len(plan["pairs"]), CIRCUITS * a.shots * trio.SECONDS_PER_RUN
    print(f"План {a.name}: {n} отдельных пар А–Б, {n * (n - 1) // 2} сочетаний Б1–Б2: " + ", ".join(f"QB{x + 1}–QB{y + 1}" for x, y in plan["pairs"]))
    print(f"Заданий {a.jobs}: {CIRCUITS} схем × {a.shots} запусков. Всего запусков {a.jobs * CIRCUITS * a.shots}. Одно задание: около {seconds:.0f} с, {seconds * trio.CREDITS_PER_SECOND:.1f} кр. SHA-256 плана: {plan['sha256']}")


def cmd_simulate(a) -> None:
    _, plan, _ = files(a.name)
    prob, rng, jobs = exact(plan), np.random.default_rng(a.seed), list(range(plan["jobs"]))
    print(f"СИМУЛЯТОР, искусственный эффект: {a.test}, {100 * a.size:g} %. Это проверка программы, не результат опыта.\n")
    print(report(plan, analyse(plan, [draw(plan, prob, j, rng, a.test, a.size) for j in jobs], jobs)))


def cmd_submit(a) -> None:
    files(a.name)
    trio.cmd_submit(a, circuits, CIRCUITS)


def cmd_fetch(a) -> None:
    files(a.name)
    trio.cmd_fetch(a, pack, CIRCUITS)


def cmd_analyse(a) -> None:
    files(a.name)
    trio.cmd_analyse(a, analyse, report)


def cmd_again(a) -> None:
    """The result once more from published records; needs only numpy"""
    folder = Path(a.name)
    plan, old = (json.loads((folder / f).read_text(encoding="utf-8")) for f in ("plan.json", "result.json"))
    jobs = [j for j in range(plan["jobs"]) if (folder / f"raw_{j}.npz").exists()]
    r = analyse(plan, trio.records(folder, plan, jobs), jobs)
    same = r["verdict"] == old["verdict"] and all(math.isclose(r[k]["p"], old[k]["p"], abs_tol=0.002) for k in ("with a link", "without a link") if k in old)
    print(report(plan, r) + ("\n\nПересчёт совпал с опубликованным итогом." if same else "\n\nПересчёт НЕ совпал с опубликованным итогом."))
    raise SystemExit(not same)


def main() -> None:
    p = argparse.ArgumentParser(prog="holo_quant.qhkc_iqm.pairs", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="command", required=True)
    q = s.add_parser("plan")
    q.add_argument("name")
    q.add_argument("--device", default="garnet")
    q.add_argument("--pairs", type=int, default=10)
    q.add_argument("--jobs", type=int, default=1)
    q.add_argument("--shots", type=int, default=240, help="запусков каждой схемы")
    q.add_argument("--seed", type=int)
    q.set_defaults(run=cmd_plan)
    q = s.add_parser("simulate")
    q.add_argument("name")
    q.add_argument("--test", choices=("none", "stand", "crosstalk", "line", "early", "ahead", "clumps"), default="none")
    q.add_argument("--size", type=float, default=0.05)
    q.add_argument("--seed", type=int, default=1)
    q.set_defaults(run=cmd_simulate)
    for name, f in (("submit", cmd_submit), ("fetch", cmd_fetch), ("close", trio.cmd_close), ("analyse", cmd_analyse), ("again", cmd_again)):
        q = s.add_parser(name)
        q.add_argument("name")
        q.set_defaults(run=f)
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a.run(a)


if __name__ == "__main__":
    main()
