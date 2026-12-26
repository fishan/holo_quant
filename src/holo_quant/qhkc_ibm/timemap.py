"""Seventh own experiment, "map of time": when, how long and how many times must A be turned for B1 and B2 to begin to agree? The owner's questions.

    python -m holo_quant.qhkc_ibm.timemap plan NAME --device D     simulate NAME [--test before|after|hold|swing|clumps|together|crosstalk --size S]
                                          submit NAME [--jobs N]     fetch NAME     analyse NAME     again FOLDER

Two schemes run side by side in the same moments:

    pairs     B1 - A1 - coin - A2 - B2: two separate pairs, A1 linked with B1, A2 with B2. B1 and B2 are free of each other in every direction. The coin turns A1 and A2 at the same moment.
    triple    B1 - . - A - . - B2 with a coin next to A: one A linked with both B, as in ``trio``. B1 and B2 are free of each other only along 90 degrees.

The coin is a qubit. Right before the action it is brought to an even superposition, and it decides by itself whether A is turned by 90 degrees (controlled gates); then it is read. Nobody knows the
choice in advance, neither the program nor the machine, so a response that comes EARLIER than the action cannot come from the list of commands. B is always read along 90 degrees. The actions:

    moment    A is turned once; B1 and B2 are read 4 us before the coin is tossed, together with the turn, or 0, 2, 10, 40 us after it
    hold      A is turned, held for 0.2, 2 or 10 us and turned back; B1 and B2 are read 12 us after the first turn
    swing     A is turned there and back 1, 4 or 16 times without a pause; then B1 and B2 are read

Each is done twice: A is read right after its action, or only after B1 and B2. In a third of the cells there is no link, with the same pulses.

Rules, fixed before any run. A triple counts if |XXX| + (sum of three ZZ) / 2 > 3/2, two pairs count if |XX| + |ZZ| > 1 for both, by three standard errors. First family: for each scheme and each of the
24 conditions, does the share of B1 = B2 depend on the coin (in every group and on average; the smallest p is multiplied by the number of tests, 96). Second family, a correlation of unknown kind when
the action is done in both places: neighbouring repetitions alike, two groups alike at the same moment, B of different groups alike at the same moment (p multiplied by 3). A signal is p < 0.01,
crosstalk if the cells without a link show it as well. The coin is independent of everything
else in every single repetition, so the errors are those of coin tosses and slow drifts do not matter. Results of A serve only to prove the link.
"""
from __future__ import annotations

import argparse
import json
import math
import secrets
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm

from . import __main__ as program, journal, keyed, partial, plan as planning, response

SLOTS, PAUSE, OVERHEAD, ALPHA, LONG = 60, 3e-5, 3.2, 0.01, 12e-6
# (what, seconds or number of swings)
ACTIONS = [("moment", -4e-6), ("moment", None), ("moment", 0.0), ("moment", 2e-6), ("moment", 10e-6), ("moment", 40e-6), ("hold", 0.2e-6), ("hold", 2e-6), ("hold", 10e-6), ("swing", 1), ("swing", 4), ("swing", 16)]
PROOF = len(ACTIONS)                                                                          # B along 0 degrees: only for the proof of the link
STEPS = [(int(k) // 2, bool(k % 2)) for k in np.random.default_rng(7).permutation(2 * (PROOF + 1))]      # (action, A is read at once), mixed, the same in every run
WORDS = ["Б за 4 мкс ДО броска монеты", "Б одновременно с поворотом", "Б сразу после", "Б через 2 мкс", "Б через 10 мкс", "Б через 40 мкс", "удержание 0,2 мкс", "удержание 2 мкс", "удержание 10 мкс",
         "качнули 1 раз", "качнули 4 раза", "качнули 16 раз"]


def particles(g: list) -> tuple[tuple, tuple, int]:
    """(both B, all A, coin) of a group: 5 qubits are two pairs, 6 are a triple"""
    return ((g[0], g[4]), (g[1], g[3]), g[2]) if len(g) == 5 else ((g[0], g[4]), (g[2],), g[5])


def choose(edges, cost: dict, wanted: int) -> list[list[int]]:
    """Cheapest groups that do not touch one another, two pairs and a triple in turn"""
    near: dict = {}
    for a, b in edges:
        near.setdefault(a, set()).add(b)
        near.setdefault(b, set()).add(a)
    chains = [[p, x, a, y, q] for a in near for x, y in combinations(sorted(near[a]), 2) for p in sorted(near[x] - {a}) for q in sorted(near[y] - {a}) if len({p, x, a, y, q}) == 5 and q not in near[p]]
    price = lambda g: (sum(cost.get(q, 1.0) for q in g), g)                                   # noqa: E731
    found = [sorted(chains, key=price), sorted([c + [k] for c in chains for k in sorted(near[c[2]] - set(c))], key=price)]
    taken, blocked, misses = [], set(), 0
    while len(taken) < wanted and misses < 2:
        g = next((g for g in found[(len(taken) + misses) % 2] if not blocked & set(g) and price(g)[0] < 0.3), None)
        if g is None:
            misses += 1
            continue
        taken.append([int(q) for q in g])
        blocked |= set(g) | {y for q in g for y in near[q]}
    return taken


def make(name: str, device: str, groups, jobs: int, rounds: int, seed: int) -> dict:
    """link[job][slot][step][group] = 1 / 0, two thirds linked"""
    rng = np.random.default_rng(seed)
    link = [np.stack([np.stack([rng.permutation(np.arange(SLOTS) % 3 > 0) for _ in groups], 1) for _ in STEPS], 1).astype(int).tolist() for _ in range(jobs)]
    body = {"name": name, "device": device, "kind_of_plan": "map of time", "groups": [list(map(int, g)) for g in groups], "jobs": jobs, "rounds": rounds, "seed": seed, "link": link}
    return {**body, "sha256": planning.digest(body)}


# ====================================================================== circuit
class Clock:
    """A circuit in which every waiting is written out: nothing is left to the scheduler of the machine. Without a target all durations are zero."""

    def __init__(self, circuit, qubits, target):
        self.c, self.target, self.now = circuit, target, {q: 0 for q in qubits}

    def length(self, name: str, qubits) -> int:
        return 0 if self.target is None or name == "rz" else int(round(self.target[name][tuple(qubits)].duration / self.target.dt))

    def gate(self, name: str, *qubits, angle=None, bit=None) -> None:
        if len(qubits) == 2:
            self.align(qubits)
        if name == "measure":
            self.c.measure(qubits[0], bit)
        elif name == "rz":
            self.c.rz(angle, qubits[0])
        else:
            getattr(self.c, name)(*qubits)
        for q in qubits:
            self.now[q] += self.length(name, qubits)

    def wait(self, qubits, seconds: float) -> None:
        if self.target is not None and seconds > 0:
            for q in qubits:
                n = response.ticks(seconds, self.target.dt)
                self.c.delay(n, q, unit="dt")
                self.now[q] += n

    def align(self, qubits) -> None:
        end = max(self.now[q] for q in qubits)
        for q in qubits:
            if self.now[q] < end:
                self.c.delay(end - self.now[q], q, unit="dt")
                self.now[q] = end

    def together(self) -> None:
        self.align(self.now)
        self.c.barrier(list(self.now))

    def ry(self, q, angle) -> None:
        """rz(pi) sx rz(pi + angle) sx turns by the angle about y"""
        self.gate("sx", q)
        self.gate("rz", q, angle=math.pi + angle)
        self.gate("sx", q)
        self.gate("rz", q, angle=math.pi)

    def h(self, q) -> None:
        self.gate("rz", q, angle=math.pi / 2)
        self.gate("sx", q)
        self.gate("rz", q, angle=math.pi / 2)

    def cx(self, a, b) -> None:
        self.h(b)
        self.gate("cz", a, b)
        self.h(b)


def build(plan: dict, qubits: int, target=None, steps=None, measure: bool = True):
    """Parameters: phases of the source (2) for every step and group. Registers: b (B1, B2), a (A1, A2; a triple has only the first), k (coin)."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import Parameter

    groups, steps = plan["groups"], STEPS if steps is None else steps
    n, used = len(steps), [q for g in groups for q in g]
    c = QuantumCircuit(QuantumRegister(qubits, "q"), *(ClassicalRegister(w * n * len(groups), name) for name, w in (("b", 2), ("a", 2), ("k", 1))))
    par, t = [[[Parameter(f"s{r:02d}g{g:02d}{x}") for x in "pb"] for g in range(len(groups))] for r in range(n)], Clock(c, used, target)
    many = [(i, *particles(g)) for i, g in enumerate(groups)]

    def act(times: int = 1):
        """If the coin is 1, A is reflected about the axis at 45 degrees: 0 and 90 degrees change places. Twice is back."""
        for _ in range(times):
            for _, _, all_a, coin in many:
                for a in all_a:
                    t.ry(a, -math.pi / 4)
                    t.gate("cz", coin, a)
                    t.ry(a, math.pi / 4)

    def turn_b(action):
        for _, both, _, _ in many:
            for q in both:
                alpha, phi = response.phases("z" if action == PROOF else "x")
                t.gate("rz", q, angle=alpha)
                t.gate("sx", q)
                t.gate("rz", q, angle=phi)
                t.gate("sx", q)

    def read(who, r):
        for i, both, all_a, coin in many if measure else ():
            for name, q, bit in (*(("b", q, (2 * i + k) * n + r) for k, q in enumerate(both)), *(("a", q, (2 * i + k) * n + r) for k, q in enumerate(all_a)), ("k", coin, i * n + r)):
                if name in who:
                    t.gate("measure", q, bit=c.cregs["bak".index(name)][bit])

    def rest(seconds: float, also_a: bool):
        """B waits; two flips at 1/4 and 3/4 of the time remove the slow drift of the frequencies"""
        who = [q for _, both, all_a, _ in many for q in (both + all_a if also_a else both)]
        if seconds < 1e-6 or target is None:
            t.wait(who, seconds)
            return
        for part in (0.25, 0.5):
            t.wait(who, seconds * part)
            for q in who:
                t.gate("x", q)
        t.wait(who, seconds * 0.25)

    for r, (action, at_once) in enumerate(steps):
        what, value = ACTIONS[action] if action < PROOF else ("moment", 0.0)
        for _ in range(2):
            for q in used:
                t.gate("reset", q)
            t.together()
        for (i, both, all_a, _), g in zip(many, groups):
            for a in all_a:
                t.gate("sx", a)
                t.gate("rz", a, angle=par[r][i][0])
                t.gate("sx", a)
                t.gate("rz", a, angle=par[r][i][1])
            if len(all_a) == 2:
                for a, b in zip(all_a, both):
                    t.cx(a, b)
            else:
                for near, far in ((g[1], g[0]), (g[3], g[4])):
                    t.cx(g[2], near)
                    t.cx(near, far)
                    t.cx(far, near)
        t.together()                                                                         # linked and separate from here on
        early = what == "moment" and (value is None or value < 0)
        if early:
            turn_b(action)
            t.together()
        if what == "moment" and value is not None and value < 0:
            read("b", r)
            t.together()
            t.wait(used, -value - (t.length("measure", (groups[0][0],)) * target.dt if target is not None and measure else 0))
            t.together()
        for *_, coin in many:
            t.h(coin)                                                                        # the coin is tossed now
        t.together()
        if what == "moment" and value is None:
            read("b", r)                                                                     # starts together with the turn
        act(1 if what == "moment" else 2 * value if what == "swing" else 1)
        if early:
            t.align([q for _, _, all_a, coin in many for q in (*all_a, coin)])
            read("ka", r)
        else:
            t.together()
            left = 0.0 if what == "swing" else value
            if what == "hold":
                rest(value, True)
                t.together()
                act()
                t.together()
                left = LONG - value
            read("ka" if at_once else "k", r)
            rest(left, not at_once)
            turn_b(action)
            t.align([q for _, both, _, _ in many for q in both])
            read("b", r)
            if not at_once:
                t.together()
                read("a", r)
        t.together()
    return c, [p for row in par for pair in row for p in pair]


def values(plan: dict, job: int) -> np.ndarray:
    """[slot, parameter]"""
    phases = np.array([partial.source(0.0), partial.source(0.5)])
    return phases[np.array(plan["link"][job])].reshape(SLOTS, -1)


# ====================================================================== records
def unpack(raw: dict, groups: int) -> dict:
    """Packed bits [slot, round, byte] -> same (B1 = B2: +1 / -1), b1, a (A1 + 2 A2), coin [slot, round, step, group]"""
    n = len(STEPS)
    b, a, k = (keyed.unpack(raw[name], w * n * groups).reshape(*raw[name].shape[:2], groups, w, n).transpose(0, 1, 4, 2, 3) for name, w in (("b", 2), ("a", 2), ("k", 1)))
    return {"same": (1 - 2 * (b[..., 0] ^ b[..., 1]).astype(np.int8)).astype(np.int8), "b1": b[..., 0], "a": a[..., 0] + 2 * a[..., 1], "coin": k[..., 0]}


def count(plan: dict, job: int, x: dict) -> dict:
    """n [step, group, link, coin, A1 + 2 A2, B1, B1 = B2] and sums for the second family [linked or not, kind of clump, both turned or not, (sum, number)]"""
    link, groups = np.array(plan["link"][job]), len(plan["groups"])
    big = np.broadcast_to(link[:, None], x["same"].shape)
    code = ((((big * 2 + x["coin"]) * 4 + x["a"]) * 2 + x["b1"]) * 2 + (x["same"] > 0)).astype(np.int16)
    n = np.array([[np.bincount(code[:, :, r, g].ravel(), minlength=64) for g in range(groups)] for r in range(len(STEPS))]).reshape(len(STEPS), groups, 2, 2, 4, 2, 2)
    clumps, along, coin = np.zeros((2, 3, 2, 2)), np.array([a != PROOF for a, _ in STEPS]), x["coin"].astype(np.int8)
    next_to = np.nonzero(along[1:] & along[:-1])[0]

    def couples(v):
        """Sum of v_g v_h over all couples of groups in the same repetition"""
        return int((v.sum(-1, dtype=np.int32) ** 2 - (v ** 2).sum(-1, dtype=np.int32)).sum(dtype=np.int64)) // 2

    for linked in (0, 1):
        use = (big == linked).astype(np.int8)
        for kind, sign in enumerate((x["same"], x["same"], (1 - 2 * x["b1"]).astype(np.int8))):
            all_, on = (use * sign)[:, :, along], (use * sign * coin)[:, :, along]
            if kind:
                sums = [(couples(v), couples(w)) for v, w in ((all_, use[:, :, along]), (on, (use * coin)[:, :, along]))]
            else:
                sums = [(int((v[:, :, next_to] * v[:, :, next_to + 1]).sum(dtype=np.int64)), int((w[:, :, next_to] * w[:, :, next_to + 1]).sum(dtype=np.int64)))
                        for v, w in ((use * sign, use), (use * sign * coin, use * coin))]
            clumps[linked, kind, 1] = sums[1]
            clumps[linked, kind, 0] = np.subtract(sums[0], sums[1])                           # all couples minus those with both turned
    return {"n": n, "clumps": clumps}


# ====================================================================== analysis
def linked(n: np.ndarray, groups: list) -> list[dict]:
    """A triple: |XXX| + (sum of three ZZ) / 2 against 3/2. Two pairs: the smaller |XX| + |ZZ| against 1. A is read at once."""
    x, z = n[STEPS.index((2, True)), :, 1, 1], n[STEPS.index((PROOF, True)), :, 1, 0]           # [group, A, B1, B1 = B2]
    k, b1, same = np.indices((4, 2, 2))
    a1, a2, b1, same = 1 - 2 * (k & 1), 1 - 2 * (k >> 1), 1 - 2 * b1, 2 * same - 1

    def mean(w, v):
        m = float((w * v).sum() / w.sum())
        return m, float((w * (v - m) ** 2).sum() / w.sum() ** 2)

    out = []
    for g, group in enumerate(groups):
        if len(group) == 5:
            each = [(mean(x[g], a * b), mean(z[g], a * b)) for a, b in ((a1, b1), (a2, b1 * same))]
            value, var = min((abs(p[0]) + abs(q[0]), p[1] + q[1]) for p, q in each)
        else:
            p, q = mean(x[g], a1 * same), mean(z[g], (a1 * b1 * (1 + same) + same) / 2)
            value, var = abs(p[0]) + q[0], p[1] + q[1]
        out.append({"witness": value, "se": math.sqrt(var), "limit": 1.0 if len(group) == 5 else 1.5})
    return out


def contrast(n: np.ndarray, link: int) -> list[dict]:
    """For every condition: share of B1 = B2 with A turned minus not turned"""
    out = []
    for r, (action, at_once) in enumerate(STEPS):
        if action == PROOF:
            continue
        m = n[r, :, link].sum((2, 3))                                                        # [group, coin, B1 = B2]
        size, same = m.sum(-1), m[..., 1]
        share, pooled = same / size, same.sum(-1) / size.sum(-1)
        d, v = share[:, 1] - share[:, 0], pooled * (1 - pooled) * (1 / size[:, 0] + 1 / size[:, 1])
        weight = (1 / v) / (1 / v).sum()
        mean, se = float((d * weight).sum()), float(math.sqrt(1 / (1 / v).sum()))
        t = n[r, :, link].sum((0, 3))                                                        # [coin, A1 + 2 A2, B1 = B2]
        t = np.stack([t[:, 0] + t[:, 3], t[:, 1] + t[:, 2]], 1)                              # A = 0, or A1 and A2 equal; A = 1, or different
        out.append({"action": action, "at_once": at_once, "effect": [mean, se], "p": [float(chi2.sf((d ** 2 / v).sum(), len(d))), float(2 * norm.sf(abs(mean) / se))],
                    "share": [float(same[:, c].sum() / size[:, c].sum()) for c in (0, 1)], "sorted": [[float(t[c, a, 1] / max(1, t[c, a].sum())) for a in (0, 1)] for c in (0, 1)], "counts": n[r, :, link].sum(0).tolist()})
    return sorted(out, key=lambda i: (i["action"], not i["at_once"]))


KINDS = {"neighbours": "соседние повторы", "between groups": "цепочки в один момент", "between B": "Б разных цепочек"}
SCHEMES = {"pairs": (5, "ПАРЫ А1–Б1 и А2–Б2"), "triples": (6, "ТРОЙКИ, одна А и две Б")}


def clump(s: np.ndarray) -> dict:
    """s [kind, both turned or not, (sum, number)]"""
    out = {}
    for name, (no, yes) in zip(KINDS, s):
        d, se = yes[0] / yes[1] - no[0] / no[1], math.sqrt(1 / yes[1] + 1 / no[1])
        out[name] = {"effect": [float(d), se], "p": min(1.0, 3 * float(2 * norm.sf(abs(d) / se)))}
    return out


def analyse(plan: dict, counts: list[dict], jobs: list[int]) -> dict:
    if planning.digest(plan) != plan["sha256"]:
        raise ValueError("the plan was changed after it had been made")
    n, s = sum(c["n"] for c in counts), sum(c["clumps"] for c in counts)
    w = linked(n, plan["groups"])
    good = [g for g, x in enumerate(w) if x["witness"] - 3 * x["se"] > x["limit"]]
    out = {"link": w, "linked": good, "jobs": len(jobs), "repetitions_per_group": int(n[:, 0].sum())}
    if len(good) < 2:
        return {**out, "verdict": "no link"}
    sets = {s: [g for g in good if len(plan["groups"][g]) == size] for s, (size, _) in SCHEMES.items()}
    out["map"] = {name: {s: contrast(n[:, m], e) for s, m in sets.items() if m} for name, e in (("with a link", 1), ("without a link", 0))}
    out["p"] = {name: min(1.0, 2 * sum(map(len, schemes.values())) * min(p for rows in schemes.values() for i in rows for p in i["p"])) for name, schemes in out["map"].items()}
    out["clumps"] = {name: clump(s[e]) for name, e in (("with a link", 1), ("without a link", 0))}      # all groups, also those that do not count
    a, b = (out["p"][k] < ALPHA for k in ("with a link", "without a link"))
    c, d = (min(i["p"] for i in out["clumps"][k].values()) < ALPHA for k in ("with a link", "without a link"))
    out["verdict"] = "nothing" if not a else "crosstalk" if b else "unexplained"
    out["verdict_clumps"] = "nothing" if not c else "crosstalk" if d else "unexplained"
    return out


TEXT = {"nothing": "Карта времени: ни в один момент и ни при какой длительности совпадение Б1 и Б2 НЕ зависит от поворота А.",
        "crosstalk": "Карта времени: зависимость есть, но и у троек без связи: это помеха чипа.",
        "unexplained": "Карта времени: совпадение Б1 и Б2 зависит от поворота А, без связи этого нет. НЕОБЪЯСНЁННЫЙ СИГНАЛ, ещё не открытие: повторить на других кубитах и другой машине.",
        "no link": "Связь не подтверждена, проверка невозможна."}
CLUMPS = {"nothing": "Слипания (корреляции неизвестного вида) НЕ видно.", "crosstalk": "Слипание есть и у троек без связи: это память или помеха чипа.",
          "unexplained": "Есть слипание при повороте А, без связи его нет. НЕОБЪЯСНЁННЫЙ СИГНАЛ, ещё не открытие."}


def report(plan: dict, r: dict) -> str:
    L = [f"Опыт {plan['name']} на {plan['device']}: повторов на цепочку {r['repetitions_per_group']}.", "", TEXT[r["verdict"]]] + ([CLUMPS[r["verdict_clumps"]]] if "clumps" in r else [])
    L += ["", f"Связь подтверждена у {len(r['linked'])} цепочек из {len(plan['groups'])}:"]
    for i, (g, w) in enumerate(zip(plan["groups"], r["link"])):
        both, all_a, coin = particles(g)
        name = f"пары А{all_a[0]}–Б{both[0]}, А{all_a[1]}–Б{both[1]}" if len(g) == 5 else f"тройка Б{both[0]}–А{all_a[0]}–Б{both[1]}"
        L.append(f"  {name + f', монета {coin}':<40}{w['witness']:.3f} ± {w['se']:.3f} (без связи не больше {w['limit']:g})" + ("" if i in r["linked"] else "   НЕ зачтена"))
    if "map" not in r:
        return "\n".join(L)
    L += ["", "На сколько поворот А меняет долю Б1 = Б2, %. «Сразу» и «потом»: когда читают А."]
    for s, rows in r["map"]["with a link"].items():
        L += ["", f"  {SCHEMES[s][1]:<31}{'связаны, сразу':<20}{'связаны, потом':<20}{'без связи, сразу':<20}{'без связи, потом':<20}{'если А1 = А2 / нет' if s == 'pairs' else 'если А = 0 / 1'}"]
        for k, word in enumerate(WORDS):
            cells = [next(i for i in r["map"][name][s] if i["action"] == k and i["at_once"] == at_once) for name in ("with a link", "without a link") for at_once in (True, False)]
            L.append(f"  {word:<31}" + "".join(f"{100 * i['effect'][0]:+.3f} ± {100 * i['effect'][1]:.3f}".ljust(20) for i in cells) + " / ".join(f"{100 * v:.0f}" for v in cells[0]["sorted"][1]))
    L += ["", f"Самое сильное из всех условий, с поправкой на их число (порог p < {ALPHA}): со связью p = {r['p']['with a link']:.3g}, без связи p = {r['p']['without a link']:.3g}"]
    for key, name in (("with a link", "со связью"), ("without a link", "без связи")):
        L.append(f"Слипание, {name}: " + ", ".join(f"{label} {100 * r['clumps'][key][k]['effect'][0]:+.3f} ± {100 * r['clumps'][key][k]['effect'][1]:.3f} %, p = {r['clumps'][key][k]['p']:.3g}"
                                                     for k, label in KINDS.items()))
    return "\n".join(L)


# ====================================================================== simulation
def exact(plan: dict, device=None) -> np.ndarray:
    """P(A1 + 2 A2, B1, B2, coin) [group, action, link, 4, 2, 2, 2] with the gate and reading errors of a processor model; losses while waiting are not modelled"""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel

    noise = NoiseModel.from_backend(device) if device else None
    sim, circuits = AerSimulator(method="density_matrix", noise_model=noise), []
    errors = {e["gate_qubits"][0][0]: np.array(e["probabilities"]) for e in noise.to_dict()["errors"] if e["type"] == "roerror"} if noise else {}
    for g in plan["groups"]:
        both, all_a, coin = particles(g)
        for action in range(PROOF + 1):
            c, par = build({"groups": [g]}, max(g) + 1, None, [(action, True)], measure=False)
            c.save_probabilities([coin, *both[::-1], *all_a], label="p")                      # the last one is the highest bit
            circuits += [c.assign_parameters(dict(zip(par, partial.source(q)))) for q in (0.0, 0.5)]
    r = sim.run(circuits, shots=1).result()
    if not r.success:
        raise SystemExit(r.status)
    out = np.zeros((len(plan["groups"]), PROOF + 1, 2, 4, 2, 2, 2))
    for i, g in enumerate(plan["groups"]):
        both, all_a, coin = particles(g)
        for k in range(2 * (PROOF + 1)):
            v = r.data(i * 2 * (PROOF + 1) + k)["p"].reshape((2,) * (3 + len(all_a)))
            for axis, q in enumerate((*all_a[::-1], *both, coin)):
                v = np.moveaxis(np.tensordot(v, errors.get(q, np.eye(2)), (axis, 0)), -1, axis)
            out[i, k // 2, k % 2, :2 ** len(all_a)] = v.reshape(-1, 2, 2, 2)
    return out


def draw(plan: dict, prob: np.ndarray, job: int, rng, effect: str = "none", size: float = 0.0, rounds: int | None = None) -> dict:
    """Single repetitions. With a link and A turned (coin 1), B1 = B2 becomes more frequent by ``size``: 'before' if B is read before the turn, 'after' 2 us after it or later, 'hold' in proportion to the
    time of holding (``size`` at 10 us), 'swing' in proportion to the number of swings (``size`` at 16), 'crosstalk' always, with or without a link. 'clumps': the kind is taken over from the repetition
    before, 'together': groups share one kind, both in a share ``size`` of the repetitions with A turned."""
    link, n = np.array(plan["link"][job]), rounds or plan["rounds"]
    shape = (SLOTS, n, len(STEPS), len(plan["groups"]))
    out = {k: np.zeros(shape, np.int8) for k in ("same", "b1", "a", "coin")}
    for r, (action, _) in enumerate(STEPS):
        for g in range(shape[3]):
            p = prob[g, action].reshape(2, 32).cumsum(-1)
            v = np.minimum((rng.random((SLOTS, n, 1)) > p[link[:, r, g], None]).sum(-1), 31)
            out["a"][:, :, r, g], out["b1"][:, :, r, g], b2, out["coin"][:, :, r, g] = v >> 3, (v >> 2) & 1, (v >> 1) & 1, v & 1
            out["same"][:, :, r, g] = np.where(out["b1"][:, :, r, g] == b2, 1, -1)
        what, value = ACTIONS[action] if action < PROOF else (None, None)
        strong = {"before": what == "moment" and value is not None and value < 0, "after": what == "moment" and value is not None and value >= 2e-6, "hold": value / 10e-6 if what == "hold" else 0,
                  "swing": value / 16 if what == "swing" else 0, "crosstalk": what is not None}.get(effect, 0)
        on = out["coin"][:, :, r] * (1 if effect == "crosstalk" else link[:, None, r])
        if strong:
            out["same"][:, :, r][rng.random(on.shape) < 2 * size * strong * on] = 1
        if effect == "clumps" and r and what is not None and STEPS[r - 1][0] != PROOF:
            out["same"][:, :, r] = np.where(rng.random(on.shape) < size * on, out["same"][:, :, r - 1], out["same"][:, :, r])
        if effect == "together" and what is not None:
            out["same"][:, :, r] = np.where(rng.random(on.shape) < size * on, 2 * rng.integers(0, 2, (SLOTS, n, 1)) - 1, out["same"][:, :, r])
    return out


# ====================================================================== commands
def files(name: str):
    folder, plan = program.load(name)
    if plan.get("kind_of_plan") != "map of time":
        raise SystemExit("Это план другого опыта.")
    f = folder / "jobs.json"
    return folder, plan, json.loads(f.read_text()) if f.exists() else {}


def cmd_plan(a) -> None:
    if (program.ROOT / a.name).exists():
        raise SystemExit("Опыт с таким именем уже есть. Выберите другое имя.")
    backend = program.fake_device(a.device) if a.device.startswith("fake_") else program.service().backend(a.device)
    groups = choose(list(backend.coupling_map.get_edges()), program.errors(backend), a.groups)
    circuit, _ = build({"groups": groups}, backend.num_qubits, backend.target)
    slot = circuit.estimate_duration(backend.target, unit="s") + PAUSE
    rounds = int((a.seconds / a.jobs - OVERHEAD) / slot / SLOTS)
    if rounds < 10:
        raise SystemExit("Слишком мало времени.")
    plan = make(a.name, a.device, groups, a.jobs, rounds, a.seed if a.seed is not None else secrets.randbits(63))
    plan["job_seconds"] = rounds * slot * SLOTS + OVERHEAD
    plan["sha256"] = planning.digest(plan)
    keyed.store(plan)
    print(f"План {a.name}: двойных пар Б1–А1–монета–А2–Б2: " + ", ".join("–".join(map(str, g)) for g in groups if len(g) == 5))
    print("Троек Б1–А–Б2 (монета): " + ", ".join(f"{g[0]}–{g[2]}–{g[4]} ({g[5]})" for g in groups if len(g) == 6))
    print(f"Заданий {a.jobs}: {SLOTS} промежутков по {1e6 * slot:.0f} мкс × {rounds} кругов, в каждом {len(STEPS)} повторов; процессор {a.jobs * plan['job_seconds']:.0f} с.")
    print(f"Повторов на цепочку: {a.jobs * SLOTS * rounds * len(STEPS)}. SHA-256 плана: {plan['sha256']}")


def cmd_simulate(a) -> None:
    _, plan, _ = files(a.name)
    prob, rng, jobs = exact(plan, program.fake_device(plan["device"]) if plan["device"].startswith("fake_") else None), np.random.default_rng(a.seed), list(range(plan["jobs"]))
    print(f"СИМУЛЯТОР, искусственный эффект: {a.test}, {100 * a.size:g} %. Это проверка программы, не результат опыта.\n")
    print(report(plan, analyse(plan, [count(plan, j, draw(plan, prob, j, rng, a.test, a.size)) for j in jobs], jobs)))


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
        table = keyed.bind(circuit, par, values(plan, int(k)))
        journal.before_sending(folder, k, backend, circuit, table, keyed.settings(o), plan["rounds"])
        job = sampler.run([(circuit, table, plan["rounds"])])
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
            np.savez_compressed(folder / f"raw_{k}.npz", **{n: getattr(answer[0].data, n).array for n in "bak"})
            t = program.timing(job, answer, SLOTS * plan["rounds"])
            r.update(t, used=job.usage())
            print(f"   сохранено, использовано {r['used']:.0f} с")
            journal.received(folder, k, job, [f"raw_{k}.npz"], timing=t, used=r["used"])
        (folder / "jobs.json").write_text(json.dumps(sent, indent=1))


def records(folder: Path, plan: dict, jobs: list[int]) -> list[dict]:
    return [count(plan, j, unpack(dict(np.load(folder / f"raw_{j}.npz")), len(plan["groups"]))) for j in jobs]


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
    """The result once more from published records; needs only numpy and scipy"""
    folder = Path(a.name)
    plan, old = (json.loads((folder / f).read_text(encoding="utf-8")) for f in ("plan.json", "result.json"))
    jobs = [j for j in range(plan["jobs"]) if (folder / f"raw_{j}.npz").exists()]
    r = json.loads(json.dumps(analyse(plan, records(folder, plan, jobs), jobs)))
    print(report(plan, r) + ("\n\nПересчёт совпал с опубликованным итогом." if r == old else "\n\nПересчёт НЕ совпал с опубликованным итогом."))
    raise SystemExit(r != old)


def main() -> None:
    p = argparse.ArgumentParser(prog="holo_quant.qhkc_ibm.timemap", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="command", required=True)
    q = s.add_parser("plan")
    q.add_argument("name")
    q.add_argument("--device", required=True)
    q.add_argument("--groups", type=int, default=14)
    q.add_argument("--jobs", type=int, default=5)
    q.add_argument("--seconds", type=float, default=280, help="время процессора на весь опыт")
    q.add_argument("--seed", type=int)
    q.set_defaults(run=cmd_plan)
    q = s.add_parser("simulate")
    q.add_argument("name")
    q.add_argument("--test", choices=("none", "before", "after", "hold", "swing", "clumps", "together", "crosstalk"), default="none")
    q.add_argument("--size", type=float, default=0.01)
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
