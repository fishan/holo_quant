"""Separate pairs, or triples, born in a turned position on a processor of IQM (Garnet): do B1 and B2 stand up when A is turned? The owner's idea.

    python -m holo_quant.qhkc_iqm.pairs plan NAME [--triples --shots N --jobs J] | simulate NAME [--test stand] | submit NAME | fetch NAME | analyse NAME | again FOLDER | each FOLDER

A and B of a pair are linked, sqrt 0.75 |00> + sqrt 0.25 |11> (link 87 %), and right after that both are turned to the position of birth, 0 or 90 degrees, one for all pairs of a circuit. So it is known
in advance where a B that has "stood up" would point. The pairs stay separate and do not touch. Then all A are turned at the same moment to 0, 30, 60 or 90 degrees, and all B are read at the same
moment, along 0 or 90 degrees. The results of A are not used to look for the signal.

    early    B is read first, A is turned afterwards          same    A is turned and B is read at once
    hold 1   A stays turned for 1 us before B is read         hold 4  the same for 4 us
    read     as "same", and A is read at the same moment as B; this proves the link as well

With ``--triples`` one A is linked with two B, sqrt 0.75 |000> + sqrt 0.25 |111>, and right after that every particle is turned to a position of birth
of ITS OWN: the plan draws for each of them 0 or 90 degrees, never all three alike, and in half of the circuits all are exchanged (0 for 90). Everything is counted from the own position of the particle: B
is read along or across its birth, A is turned towards or away from its birth. So two things are looked at: B against its own position of birth, and B1 against B2 of the same triple. Known physics: linked together, B1 and B2 agree always along the birth and by chance
(50 %) across it, whatever is done to A.

Circuits without a link get the same pulses. Their B stand in the position of birth for certain: they are the control and also show what success would look like.

Rules, fixed before any run. A pair or triple counts if 2 P(all its particles agree along the birth) - 1 + |E(product of all across it)| > 1 by three standard errors. This is impossible without
entanglement, for a triple without entanglement of all three: |E| <= 2 (1 - P) for every mixture of states in which one particle is separate. The question: do B alone or B1 and B2 together
(separate pairs: B of every two pairs; triples: both B of a triple) depend on the angle of A? Statistics, for every moment of reading and for all of them together:

    follow          B goes to the angle of A (and B1, B2 together)
    repeat          B makes the same turn as A, starting from the position of birth (and together)
    home            B returns to its own position of birth when A is turned to its own (and together); the position is not taken from the plan but from the records themselves, from the circuits in
                    which B is read before A is turned, for every B separately: this is the memory of its birth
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
CIRCUITS, PART = len(CELLS), 80                                                                # IQM takes at most 100 circuits at once: a job of the plan is sent in three parts, "0a", "0b", "0c"


# ====================================================================== plan: a group is [A, B] or [A, B1, B2]
def second_particles(groups) -> np.ndarray:
    """Number of the group for every B, in the order of the bits"""
    return np.array([g for g, p in enumerate(groups) for _ in p[1:]])


def couples(groups, chosen: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Places of the B of the chosen groups; numbers of B1 and B2 among them: B of a triple, or of every two separate pairs"""
    owner = second_particles(groups)
    use = np.nonzero(np.isin(owner, chosen))[0]
    triples = len(groups[0]) == 3
    return use, *np.array([(i, k) for i, k in combinations(range(len(use)), 2) if not triples or owner[use[i]] == owner[use[k]]]).T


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
    """cells[job][circuit in the order of execution] = [link, position of birth, direction of B, moment, angle of A]; own[group][particle] = 1: for this particle every angle x of the cell means 90 - x"""
    rng = np.random.default_rng(seed)
    own = [[int(i) for i in f"{rng.integers(1, 7):03b}"] if len(p) == 3 else [0, 0] for p in pairs]
    body = {"name": name, "device": device, "kind_of_plan": KIND, "pairs": [list(map(int, p)) for p in pairs], "own": own, "jobs": jobs, "shots": shots, "seed": seed, "cells": [CELLS[rng.permutation(CIRCUITS)].tolist() for _ in range(jobs)]}
    return {**body, "sha256": planning.digest(body)}


# ====================================================================== circuits in the native gates r and cz
def turned(angle, own):
    """The angle on the chip for an angle of the plan"""
    return np.where(np.array(own) == 1, 90 - angle, angle)


def build(pairs, cell, qubits: int, measure: bool = True, own=None):
    """Bits: B of all groups, then A of all groups if it is read"""
    from qiskit import QuantumCircuit

    link, birth, direction, when, angle = cell
    when, used, first, seconds = WHEN[when], [q for p in pairs for q in p], [p[0] for p in pairs], [q for p in pairs for q in p[1:]]
    n, own = len(seconds), dict(zip(used, [i for p in own for i in p] if own else [0] * len(used)))
    c = QuantumCircuit(qubits, n + len(first) * (when == "read"))

    def prepare(q, degrees):
        for phase in trio.pulses(degrees):
            c.r(math.pi / 4, phase, q)

    def turn(q, degrees):
        """Brings the axis at this angle to z: the way back of ``prepare``"""
        for phase in reversed(trio.pulses(degrees)):
            c.r(math.pi / 4, phase + math.pi, q)

    for a in first:
        prepare(a, SOURCE[link])
    for b in seconds:
        c.r(math.pi / 2, -math.pi / 2, b)
    c.barrier(used)
    for i in range(1, len(pairs[0])):
        for p in pairs:
            c.cz(p[0], p[i])
        c.barrier(used)
    for b in seconds:
        c.r(math.pi / 2, math.pi / 2, b)
    c.barrier(used)
    for q in used:                                                                            # born: all particles get the same turn
        prepare(q, float(turned(birth, own[q])))
    c.barrier(used)
    if when != "early":
        for a in first:
            turn(a, float(turned(angle, own[a])))
        c.barrier(used)
    if when in WAIT:                                                                          # A stays turned; two half turns of B keep its direction while it waits
        for part in (1, 2, 1):
            for q in used:
                c.delay(part * WAIT[when] / 4, q, unit="s")
            c.barrier(used)
            if part == 2 or c.count_ops().get("delay", 0) == len(used):
                for b in seconds:
                    c.r(math.pi, math.pi / 2, b)
                c.barrier(used)
    for b in seconds:
        turn(b, float(turned(direction, own[b])))
    c.barrier(used)
    if measure:
        for i, b in enumerate(seconds):
            c.measure(b, i)
        if when == "read":
            for g, a in enumerate(first):
                c.measure(a, n + g)
    if when == "early":
        c.barrier(used)
        for a in first:
            turn(a, float(turned(angle, own[a])))
    return c


def parts(plan: dict) -> list[str]:
    return [f"{j}{'abc'[k]}" for j in range(plan["jobs"]) for k in range(CIRCUITS // PART)]


def cells_of(plan: dict, part: str) -> list:
    k = "abc".index(part[-1]) * PART
    return plan["cells"][int(part[:-1])][k:k + PART]


def circuits(plan: dict, part: str, qubits: int) -> list:
    return [build(plan["pairs"], cell, qubits, own=plan["own"]) for cell in cells_of(plan, part)]


# ====================================================================== records
def pack(plan: dict, cells: list, memories: list[list[str]]) -> dict:
    """b [circuit, run, byte], a [circuit in which A is read, run, byte]"""
    n, read, a, b = len(second_particles(plan["pairs"])), WHEN.index("read"), [], []
    for cell, m in zip(cells, memories):
        x = trio.bits(m, n + len(plan["pairs"]) * (cell[3] == read))
        b.append(np.packbits(x[:, :n], axis=-1))
        if cell[3] == read:
            a.append(np.packbits(x[:, n:], axis=-1))
    return {"b": np.array(b), "a": np.array(a)}


def records(folder: Path, plan: dict, jobs: list[int]) -> list[dict]:
    each = [[dict(np.load(folder / f"raw_{p}.npz")) for p in parts(plan) if int(p[:-1]) == j] for j in jobs]
    return [{k: np.concatenate([x[k] for x in job]) for k in ("b", "a")} for job in each]


def signs(x: np.ndarray, n: int) -> np.ndarray:
    """+1 for a result 0, -1 for 1"""
    return 1 - 2 * np.unpackbits(x, axis=-1, count=n).astype(np.float32)


def relative(plan: dict, job: int, raw: dict) -> tuple[np.ndarray, np.ndarray]:
    """Results of A (where it is read) and of B seen from the own position of each particle: for an exchanged one the axis across its birth is reversed"""
    cells, own = np.array(plan["cells"][job]), plan["own"]
    second, read = np.array([i for p in own for i in p[1:]]), cells[:, 3] == WHEN.index("read")
    a, b = signs(raw["a"], len(own)), signs(raw["b"], len(second))
    return a * (1 - 2 * np.outer(cells[read, 4] != cells[read, 1], [p[0] for p in own]))[:, None], b * (1 - 2 * np.outer(cells[:, 2] != cells[:, 1], second))[:, None]


def features(z: np.ndarray, first, second) -> dict:
    """z [circuit, run, B] -> [circuit, B] or [circuit, couple]"""
    out = {}
    for name, v in (("one", z), ("two", z[..., first] * z[..., second])):
        out[name] = v.mean(1)
        v = v - out[name][:, None]
        out["clumps " + name] = (v[:, 1:] * v[:, :-1]).mean(1)
    return out


# ====================================================================== analysis
def linked(plan: dict, raws: list[dict], jobs: list[int]) -> list[dict]:
    owner, along, across = second_particles(plan["pairs"]), [], []
    n, size = len(plan["pairs"]), len(plan["pairs"][0])
    for raw, j in zip(raws, jobs):
        cells = np.array(plan["cells"][j])
        m = cells[:, 3] == WHEN.index("read")
        link, birth, direction, _, angle = cells[m].T
        a, b = relative(plan, j, raw)
        b = b[m]
        alike = np.stack([(b[..., owner == g] == a[..., g, None]).all(-1) for g in range(n)], -1)
        whole = np.stack([b[..., owner == g].prod(-1) * a[..., g] for g in range(n)], -1) * np.where(birth == 90, (-1.0) ** size, 1.0)[:, None, None]      # seen from the birth at 90 the axis across is reversed
        for use, out, e in ((birth == direction, along, 2.0 * alike - 1), (birth != direction, across, whole)):
            out.append(e[(link == 1) & (angle == direction) & use].reshape(-1, n))
    e = [np.concatenate(v) for v in (along, across)]
    mean = [v.mean(0) for v in e]
    return [{"witness": float(mean[0][g] + abs(mean[1][g])), "se": float(math.sqrt(sum((1 - m[g] ** 2) / len(v) for m, v in zip(mean, e))))} for g in range(n)]


def cosine(degrees):
    return np.cos(np.radians(degrees))


NAMES = ("follow one", "follow two", "repeat one", "repeat two", "home one", "home two", "any one", "any two", "each one", "each two", "clumps one", "clumps two")


def test(plan: dict, raws: list[dict], jobs: list[int], pairs: list[int], link: int, draws: int = 5000, seed: int = 0) -> dict:
    """One p for all statistics; the real order of the angles is standardised together with the draws, which keeps the test exact"""
    rng, (seconds, first, second) = np.random.default_rng(seed), couples(plan["pairs"], pairs)
    step, cells = np.array(ANGLES), [np.array(plan["cells"][j]) for j in jobs]
    data = [features(relative(plan, j, raw)[1][..., seconds], first, second) for raw, j in zip(raws, jobs)]
    label = [np.tile(np.searchsorted(step, c[:, 4]), (draws + 1, 1)) for c in cells]           # [draw, circuit]; draw 0 is the real order
    centred, table = [{k: np.zeros(v.shape) for k, v in d.items()} for d in data], np.zeros((draws + 1, len(WHEN), len(NAMES)))
    memory = {(birth, d, k): np.concatenate([x[k][(c[:, :4] == (link, birth, d, 0)).all(1)] for x, c in zip(data, cells)]).mean(0) for birth in (0, 90) for d in (0, 90) for k in ("one", "two")}      # B read before A is turned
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
        home = cosine(step - birth)
        table[:, when] += np.stack([mean["one"] @ follow, mean["two"] @ follow ** 2, mean["one"] @ repeat, mean["two"] @ repeat ** 2,
                                    *(np.einsum("daf,a,f->d", total[k], h, memory[birth, direction, k]) for k, h in (("one", home), ("two", home ** 2))), *((mean[k] ** 2).sum(-1) for k in ("one", "two")),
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
    every[..., 6:] = np.cbrt(every[..., 6:])                                                  # sums of squares: the cube root is nearly normal
    every = np.concatenate([every.reshape(draws + 1, -1), shift.reshape(draws + 1, -1)], 1)
    sd = every.std(0)
    z = (every - every.mean(0)) / np.where(sd > 1e-12, sd, np.inf)
    line = np.array([n < 6 for _ in range(len(WHEN) + 1) for n in range(len(NAMES))] + [True] * 4 * FAR)
    z = np.where(line, np.abs(z), z)
    largest, places = z.max(1), [[w, n] for w in (*WHEN, "all") for n in NAMES] + [["shift", f"{k:+d} {n}"] for k in range(-FAR, FAR + 1) if k for n in ("one", "two")]
    best = np.argsort(-z[0])[:3]
    return {"p": float((largest >= largest[0]).mean()), "strongest": [{"moment": places[i][0], "what": places[i][1], "z": float(z[0, i])} for i in best]}


def table(plan: dict, raws: list[dict], jobs: list[int], pairs: list[int]) -> list[dict]:
    """Shares of B = 0 and of B1 = B2 with standard errors from the scatter of the circuits, by link, moment, B along the birth or across it, and how far the angle of A is from the direction of B"""
    seconds, first, second = couples(plan["pairs"], pairs)
    cells = np.concatenate([plan["cells"][j] for j in jobs])
    d = [features(relative(plan, j, raw)[1][..., seconds], first, second) for raw, j in zip(raws, jobs)]
    share = [(1 + np.concatenate([x[k].mean(1) for x in d])) / 2 for k in ("one", "two")]
    away, along, out = np.abs(cells[:, 4] - cells[:, 2]), cells[:, 1] == cells[:, 2], []
    number = lambda v: [float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))]              # noqa: E731
    for link, w, line, far in product((0, 1), (*range(len(WHEN)), None), (True, False), ANGLES):
        m = (cells[:, 0] == link) & (along == line) & (away == far) & (True if w is None else cells[:, 3] == w)
        out.append({"link": link, "moment": "all" if w is None else WHEN[w], "along": line, "A_away": far, "zero": number(share[0][m]), "equal": number(share[1][m])})
    return out


def arrows(plan: dict, raws: list[dict], jobs: list[int], groups: list[int]) -> list[dict]:
    """Where every linked B points on the chip, degrees, and how long its arrow is (1 = stands for certain): before the turn of A, after A has been turned to its own position of birth, and away from it"""
    owner, own, cells = second_particles(plan["pairs"]), [i for p in plan["own"] for i in p[1:]], np.concatenate([plan["cells"][j] for j in jobs])
    qubits, share = [q for p in plan["pairs"] for q in p[1:]], np.concatenate([signs(raw["b"], len(owner)).mean(1) for raw in raws])
    out = []
    for i in np.nonzero(np.isin(owner, groups))[0]:
        birth, direction = turned(cells[:, 1], own[i]), turned(cells[:, 2], own[i])
        for born in (0, 90):
            row = {"B": int(qubits[i]), "group": int(owner[i]), "born": born}
            for name, use in (("at birth", cells[:, 3] == 0), ("A at home", (cells[:, 3] > 0) & (cells[:, 4] == cells[:, 1])), ("A away", (cells[:, 3] > 0) & (np.abs(cells[:, 4] - cells[:, 1]) == 90))):
                v = [share[(cells[:, 0] == 1) & (birth == born) & (direction == d) & use, i] for d in (0, 90)]
                z, x = (float(w.mean()) for w in v)
                runs, length = len(v[0]) * plan["shots"], math.hypot(z, x)
                row[name] = {"angle": math.degrees(math.atan2(x, z)), "se": math.degrees(math.sqrt((x * x * (1 - z * z) + z * z * (1 - x * x)) / runs) / max(length ** 2, 1e-9)), "length": length}
            out.append(row)
    return out


def analyse(plan: dict, raws: list[dict], jobs: list[int], draws: int = 5000) -> dict:
    if planning.digest(plan) != plan["sha256"]:
        raise ValueError("the plan was changed after it had been made")
    w = linked(plan, raws, jobs)
    good = [g for g, x in enumerate(w) if x["witness"] - 3 * x["se"] > 1]
    out = {"link": w, "linked": good, "runs_per_pair": len(jobs) * CIRCUITS * plan["shots"]}
    if len(good) < 2:                                                                         # one place on the chip is not enough
        return {**out, "verdict": "no linked pairs"}
    out["table"], out["arrows"] = table(plan, raws, jobs, good), arrows(plan, raws, jobs, good)
    out["with a link"], out["without a link"] = (test(plan, raws, jobs, good, link, draws, link) for link in (1, 0))
    heard, control = (out[k]["p"] < ALPHA for k in ("with a link", "without a link"))
    return {**out, "verdict": "nothing" if not heard else "crosstalk" if control else "signal"}


TEXT = {"nothing": "Б1 и Б2 НЕ замечают поворота А1 и А2: ни порознь, ни вместе, ни при одном угле и ни в один момент.",
        "crosstalk": "Б откликаются на поворот А, но и у частиц без связи отклик есть: это помеха чипа.",
        "signal": "Б откликаются на поворот А, без связи отклика нет. НЕОБЪЯСНЁННЫЙ СИГНАЛ, ещё не открытие: повторить на других парах и другой машине.",
        "no linked pairs": "Связь не подтверждена, проверка невозможна."}
MOMENT = {"early": "Б прочитана ДО поворота А", "same": "сразу после поворота", "hold 1": "А держали 1 мкс", "hold 4": "А держали 4 мкс", "read": "А и Б прочитаны вместе", "all": "все моменты"}
WHAT = {"follow": "Б идёт к углу А", "repeat": "Б повторяет поворот А", "home": "Б возвращается в своё положение рождения", "any": "зависимость от угла", "each": "зависимость от угла у отдельных пар", "clumps": "слипание соседних запусков"}


def report(plan: dict, r: dict) -> str:
    L = [f"Опыт {plan['name']} на {plan['device']}: запусков {r['runs_per_pair']}.", "", TEXT[r["verdict"]], "", f"Связь подтверждена у {len(r['linked'])} из {len(plan['pairs'])} {'троек' if len(plan['pairs'][0]) == 3 else 'пар'} (число больше 1):"]
    L += [f"  А QB{p[0] + 1} – " + ", ".join(f"Б QB{b + 1}" for b in p[1:]) + f": {w['witness']:.3f} ± {w['se']:.3f}" + ("" if g in r["linked"] else "   НЕ зачтена") for g, (p, w) in enumerate(zip(plan["pairs"], r["link"]))]
    if "table" not in r:
        return "\n".join(L)
    rows = {(i["link"], i["moment"], i["along"], i["A_away"]): i for i in r["table"]}
    cell = lambda key, k: f"{100 * rows[key][k][0]:.2f} ± {100 * rows[key][k][1]:.2f}".ljust(17)      # noqa: E731
    for line, title, place, off, on in ((True, "Б читают ВДОЛЬ положения рождения", "Б в положении рождения:", "А мимо", "А туда же"), (False, "Б читают ПОПЕРЁК положения рождения", "Б в новом положении А:", "А не трогали", "А повернули туда")):
        L += ["", f"{title}, %:", f"  {'':<28}{place:<34}{'Б1 = Б2:'}", f"  {'':<28}{off:<17}{on:<17}{off:<17}{on}"]
        L.append(f"  {'ОБРАЗЕЦ, Б точно стоит там':<28}" + "".join(" " * 17 + cell((0, "all", True, 0), k) for k in ("zero", "equal")))
        L += [f"  {MOMENT[w]:<28}" + "".join(cell((1, w, line, far), k) for k in ("zero", "equal") for far in (90, 0)) for w in MOMENT]
    L += ["", "Б1 = Б2 по углу между А и направлением чтения Б, все моменты, %:", f"  {'':<28}" + "".join(f"{f'{far}°':<17}" for far in ANGLES)]
    L += [f"  {name:<28}" + "".join(cell((link, "all", line, far), "equal") for far in ANGLES) for link, line, name in ((1, True, "связаны, вдоль рождения"), (1, False, "связаны, поперёк"), (0, True, "без связи, вдоль"), (0, False, "без связи, поперёк"))]
    show = lambda v: f"{v['angle']:.0f}° ± {v['se']:.0f}°, длина {v['length']:.2f}".ljust(28)      # noqa: E731
    L += ["", "Куда смотрит каждая Б со связью (длина 1 = точно стоит, 0 = направления нет):", f"  {'':<10}{'рождена в':<12}{'запомнено до поворота А':<28}{'А в своём положении':<28}А повернули прочь"]
    L += [f"  {'QB' + str(i['B'] + 1):<10}{str(i['born']) + '°':<12}" + "".join(show(i[k]) for k in ("at birth", "A at home", "A away")) for i in r["arrows"]]
    L += ["", f"Зависят ли Б от угла А (порог p < {ALPHA}, одно число на все проверки):"]
    for key, name in (("with a link", "со связью"), ("without a link", "без связи (контроль)")):
        s = r[key]["strongest"][0]
        kind, who = s["what"].split()
        place = f"сдвиг на {kind} схем" if s["moment"] == "shift" else f"{WHAT[kind]}, {MOMENT[s['moment']]}"
        L.append(f"  {name}: p = {r[key]['p']:.3g}; самое заметное: {place}, {'Б порознь' if who == 'one' else 'Б1 и Б2 вместе'}, {s['z']:.1f} σ")
    return "\n".join(L)


def slopes(plan: dict, raws: list[dict], jobs: list[int]) -> list[dict]:
    """Added AFTER the result of pary3, for information only: the response of every single B, with a link and without it, before the turn of A and after it. 0 = B does not notice A, 1 = B stands
    wherever A is turned to. B is read across its birth, where a small turn of B shows best."""
    seconds, cells = [q for p in plan["pairs"] for q in p[1:]], np.concatenate([np.array(plan["cells"][j]) for j in jobs])
    share, out = np.concatenate([relative(plan, j, raw)[1].mean(1) for j, raw in zip(jobs, raws)]), []
    for i, q in enumerate(seconds):
        row = {"B": int(q)}
        for link, after in product((1, 0), (False, True)):
            x, y, groups = [], [], 0
            for s in STRATA[(STRATA[:, 0] == link) & (STRATA[:, 1] != STRATA[:, 2]) & ((STRATA[:, 3] > 0) == after)]:
                m = (cells[:, :4] == s).all(1)
                a = cosine(cells[m, 4] - s[2])
                x, y, groups = [*x, *(a - a.mean())], [*y, *(share[m, i] - share[m, i].mean())], groups + 1
            x, y = np.array(x), np.array(y)
            b = float(x @ y / (x @ x))
            row[f"{'link' if link else 'no link'}, {'after' if after else 'before'}"] = [b, float(math.sqrt(((y - b * x) ** 2).sum() / (len(x) - groups - 1) / (x @ x)))]
        out.append(row)
    return out


# ====================================================================== simulation
def exact(plan: dict) -> np.ndarray:
    """P(A, B) or P(A, B1, B2) [group, link, birth / 90, direction / 90, angle, result as a number with A first] with the errors of IQM's own model of Garnet, which knows nothing of the waiting"""
    from functools import reduce

    from iqm.qiskit_iqm import IQMFakeGarnet
    from qiskit_aer import AerSimulator

    noise, batch = IQMFakeGarnet().noise_model, []
    errors = {e["gate_qubits"][0][0]: np.array(e["probabilities"]) for e in noise.to_dict()["errors"] if e["type"] == "roerror"}
    for p, own in zip(plan["pairs"], plan["own"]):
        for link, birth, direction, angle in product((0, 1), (0, 90), (0, 90), ANGLES):
            c = build([p], (link, birth, direction, 1, angle), max(p) + 1, measure=False, own=[own])
            c.save_probabilities(list(reversed(p)), label="p")                                 # the first qubit of the list is the lowest bit
            batch.append(c)
    r = AerSimulator(method="density_matrix", noise_model=noise).run(batch, shots=1).result()
    if not r.success:
        raise SystemExit(r.status)
    v = np.array([r.data(k)["p"] for k in range(len(batch))]).reshape(len(plan["pairs"]), 2, 2, 2, 4, -1)
    return np.stack([x @ reduce(np.kron, [errors.get(q, np.eye(2)) for q in p]) for x, p in zip(v, plan["pairs"])])


def draw(plan: dict, prob: np.ndarray, job: int, rng, effect: str = "none", size: float = 0.0) -> dict:
    """Records as the machine returns them. Artificial effects in a share ``size`` of the runs, only with a link unless it is crosstalk:
    stand / crosstalk    B stands up at the angle of A
    line                 all B lie down at the same moment along the line of A with one common end, which is random every time: B alone shows nothing across its birth
    early                as stand, only if B is read before the turn        ahead    as stand, at the angle of A in the NEXT circuit
    clumps               B repeats its result of the run before if A is turned to the direction of B"""
    shots, cells, a, b = plan["shots"], np.array(plan["cells"][job]), [], []
    n, each, m = len(second_particles(plan["pairs"])), len(plan["pairs"]), len(plan["pairs"][0])
    for i, (link, birth, direction, when, angle) in enumerate(cells):
        p = prob[:, link, birth // 90, direction // 90, ANGLES.index(angle)].reshape(each, 2 ** m)
        v = np.minimum((rng.random((shots, each, 1)) > p.cumsum(-1)[None]).sum(-1), 2 ** m - 1)
        x, y = v >> (m - 1), np.stack([v >> k & 1 for k in range(m - 2, -1, -1)], -1).reshape(shots, n)
        goal = cells[min(i + 1, len(cells) - 1), 4] if effect == "ahead" else angle
        on = effect != "none" and (link == 1 or effect == "crosstalk") and (effect != "early" or WHEN[when] == "early")
        flip = np.array([i for p in plan["own"] for i in p[1:]]) * (birth != direction)                # the effects are defined from the own position of B
        hit, up = rng.random((shots, 1 if effect == "line" else n)) < size * on, (1 + cosine(goal - direction)) / 2
        if effect == "line":
            up = np.where(rng.random((shots, 1)) < 0.5, up, 1 - up)
        if effect == "clumps":
            for k in range(1, shots if on and angle == direction else 0):
                y[k] = np.where(hit[k], y[k - 1], y[k])
        else:
            y = np.where(hit, (rng.random((shots, n)) >= up) ^ (flip == 1), y)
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
    found = [[p[1], p[0], p[2]] for p in trio.choose(edges, cost, 20)] if a.triples else choose(edges, cost, 10)
    plan = make(a.name, a.device, found, a.jobs, a.shots, a.seed if a.seed is not None else secrets.randbits(63))
    folder.mkdir(parents=True)
    (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    journal.write(folder, "plan", ["plan.json"], sha256_of_plan=plan["sha256"], device=plan["device"])
    n, seconds = len(found), CIRCUITS * a.shots * trio.SECONDS_PER_RUN
    print(f"План {a.name}: " + (f"{n} троек (А, Б1, Б2)" if a.triples else f"{n} отдельных пар А–Б, {n * (n - 1) // 2} сочетаний Б1–Б2") + ": " + ", ".join("–".join(f"QB{q + 1}" for q in p) for p in found))
    if a.triples:
        print("Положения рождения (А, Б1, Б2), в половине схем 0° и 90° меняются местами: " + "; ".join(", ".join(f"{90 * i}°" for i in o) for o in plan["own"]))
    print(f"Заданий {a.jobs}: {CIRCUITS} схем × {a.shots} запусков. Всего запусков {a.jobs * CIRCUITS * a.shots}. Каждое идёт {CIRCUITS // PART} частями по {PART} схем; часть: около {seconds * PART / CIRCUITS:.1f} с, {seconds * PART / CIRCUITS * trio.CREDITS_PER_SECOND:.1f} кр. SHA-256 плана: {plan['sha256']}")


def cmd_simulate(a) -> None:
    _, plan, _ = files(a.name)
    prob, rng, jobs = exact(plan), np.random.default_rng(a.seed), list(range(plan["jobs"]))
    print(f"СИМУЛЯТОР, искусственный эффект: {a.test}, {100 * a.size:g} %. Это проверка программы, не результат опыта.\n")
    print(report(plan, analyse(plan, [draw(plan, prob, j, rng, a.test, a.size) for j in jobs], jobs)))


def cmd_submit(a) -> None:
    files(a.name)
    trio.cmd_submit(a, circuits, PART, parts(files(a.name)[1]))


def cmd_fetch(a) -> None:
    files(a.name)
    trio.cmd_fetch(a, lambda plan, part, answer: pack(plan, cells_of(plan, part), [answer.get_memory(i) for i in range(PART)]), None)


def cmd_analyse(a) -> None:
    folder, plan, sent = files(a.name)
    if not all("done" in sent.get(p, {}) for p in parts(plan)):
        raise SystemExit("Итог считается один раз, когда готовы все части.")
    jobs = list(range(plan["jobs"]))
    r = analyse(plan, records(folder, plan, jobs), jobs)
    (folder / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    (folder / "result.txt").write_text(report(plan, r), encoding="utf-8")
    journal.write(folder, "result", ["result.json", "result.txt"], jobs=jobs)
    print(report(plan, r))


def cmd_again(a) -> None:
    """The result once more from published records; needs only numpy"""
    folder = Path(a.name)
    plan, old = (json.loads((folder / f).read_text(encoding="utf-8")) for f in ("plan.json", "result.json"))
    jobs = list(range(plan["jobs"]))
    r = analyse(plan, records(folder, plan, jobs), jobs)
    same = r["verdict"] == old["verdict"] and all(math.isclose(r[k]["p"], old[k]["p"], abs_tol=0.002) for k in ("with a link", "without a link") if k in old)
    print(report(plan, r) + ("\n\nПересчёт совпал с опубликованным итогом." if same else "\n\nПересчёт НЕ совпал с опубликованным итогом."))
    raise SystemExit(not same)


def cmd_each(a) -> None:
    folder = Path(a.name)
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    jobs = list(range(plan["jobs"]))
    keys = ("link, after", "no link, after", "link, before", "no link, before")
    print("Отклик каждой Б на угол А (0 = не замечает, 1 = встаёт туда же). Разбор после итога, для сведения.\n" + f"  {'':<8}" + "".join(f"{x:<24}" for x in ("связь, после поворота", "без связи, после", "связь, до поворота", "без связи, до")))
    for r in slopes(plan, records(folder, plan, jobs), jobs):
        print(f"  {'QB' + str(r['B'] + 1):<8}" + "".join(f"{r[k][0]:+.3f} ± {r[k][1]:.3f}".ljust(24) for k in keys))


def main() -> None:
    p = argparse.ArgumentParser(prog="holo_quant.qhkc_iqm.pairs", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="command", required=True)
    q = s.add_parser("plan")
    q.add_argument("name")
    q.add_argument("--device", default="garnet")
    q.add_argument("--triples", action="store_true", help="одна А связана с двумя Б")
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
    for name, f in (("submit", cmd_submit), ("fetch", cmd_fetch), ("analyse", cmd_analyse), ("again", cmd_again), ("each", cmd_each)):
        q = s.add_parser(name)
        q.add_argument("name")
        q.set_defaults(run=f)
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a.run(a)


if __name__ == "__main__":
    main()
