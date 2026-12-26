"""Fifth own experiment: partly linked pairs born in a common position. Does the agreement of B1 and B2 change when A1 and A2 are turned to the position of birth? The owner's idea.

    python -m holo_quant.qhkc_ibm.partial plan NAME --device D     simulate NAME [--test match|turn|crosstalk --size S]     submit NAME     fetch NAME     analyse NAME     again FOLDER

A fully linked pair has no position of its own, and B = 0 or 1 evenly: B1 and B2 agree by chance (50 %). A partly linked pair sqrt(1 - q) |00> + sqrt(q) |11> remembers the position in which it was
born: along it B gives 0 more often, in every pair alike. Ideal particles:

    q = 0       not linked       B1 = B2 always        control
    q = 0.10    link 60 %        B1 = B2 in 82 %
    q = 0.25    link 87 %        B1 = B2 in 62.5 %

Birth: right after the linking gate both particles of every pair get the same rotation, 0 or 90 degrees, one choice for all pairs of a slot. The pairs stay separate. Then every A is turned to
0 or 90 degrees, at random and separately for each pair, at the same moment: it hits the position of birth or misses it. All B are read at the same moment along the position of birth and compared
with each other only. In 10 of 40 repetitions B is read before A is turned: the agreement at birth. All rotations are the same two pulses with other phases. In the last repetition A is read as
well: this shows the link and is not used for the question.

Rules, fixed before any run (the first version, without the position of birth, was never run). A pair counts if |E(z, z)| + |E(x, x)| > 1 by two standard errors for both partly linked kinds (at most
1 without a link). Two questions: does the agreement depend on hit / miss, and does it depend on the turn itself (0 / 90 degrees) whatever the birth. Four statistics for each question and kind of
link: effect of one A and joint effect of both, for every couple of pairs and on average. Reference: the turns are reshuffled among the slots of the same kind (the plan's own randomisation). The
largest standardised statistic gives p, multiplied by 2 for the two questions; a signal is p < 0.01. It is crosstalk if the unlinked pairs or the readings before the turn give a signal too.
The difference between the readings after the turn and at birth is reported and decides nothing: its order is not random.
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

from . import __main__ as program, journal, keyed, plan as planning, response

LINKS, REPEATS, PAUSE, OVERHEAD, ALPHA = (0.0, 0.10, 0.25), 40, 3e-5, 3.2, 0.01
KINDS = np.array([(k, birth, last) for k in range(3) for birth in (0, 1) for last in (0, 1)])   # link, position of birth, direction of B in the last repetition
EACH = 24
SLOTS = EACH * len(KINDS)
AXIS = ("z", "x")                                                                              # 0 and 90 degrees


def early(r: int) -> bool:
    """Repetitions in which B is read before A is turned"""
    return r % 4 == 1


def groups(repeats: int = REPEATS) -> tuple[list[int], list[int]]:
    """Repetitions after the turn and at birth; the last one is kept for the link."""
    return [r for r in range(repeats - 1) if not early(r)], [r for r in range(repeats - 1) if early(r)]


def source(q: float) -> tuple[float, float]:
    """(phi, beta): sx rz(phi) sx rz(beta) |0> = sqrt(1 - q) |0> + sqrt(q) |1>"""
    sx = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2
    phi = math.pi - 2 * math.asin(math.sqrt(q))
    v = sx @ np.diag([np.exp(-0.5j * phi), np.exp(0.5j * phi)]) @ sx @ np.array([1, 0])
    if abs(abs(v[1]) ** 2 - q) > 1e-9:
        raise ValueError(q)
    return phi, 0.0 if q == 0 else float(np.angle(v[0]) - np.angle(v[1]))


def make(name: str, device: str, paths, jobs: int, rounds: int, seed: int) -> dict:
    """kind[job][slot] = [link, position of birth, direction of B in the last repetition], turn[job][slot][pair] = 0 / 1"""
    rng, kinds, turns = np.random.default_rng(seed), [], []
    for _ in range(jobs):
        kind = KINDS[rng.permutation(np.repeat(np.arange(len(KINDS)), EACH))]
        t = np.zeros((SLOTS, len(paths)), int)
        for one in KINDS:
            m = np.nonzero((kind == one).all(1))[0]
            for g in range(len(paths)):
                t[m, g] = rng.permutation(np.repeat([0, 1], EACH // 2))
        kinds.append(kind.tolist())
        turns.append(t.tolist())
    body = {"name": name, "device": device, "kind_of_plan": "partial, born in a position", "paths": [list(map(int, p)) for p in paths], "links": list(LINKS), "jobs": jobs, "rounds": rounds, "seed": seed, "kind": kinds, "turn": turns}
    return {**body, "sha256": planning.digest(body)}


# ====================================================================== circuit: one, with parameters
def build(plan: dict, qubits: int, repeats: int = REPEATS, measure: bool = True):
    """Parameters in the order: source phi and beta, rotation at birth, B's alpha and phi, the same for the last repetition (all common to the pairs), then alpha and phi of A for every pair."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import Parameter

    from .circuits import cx

    paths = plan["paths"]
    used, common = [q for p in paths for q in p], [Parameter(n) for n in ("source_phi", "source_beta", "birth", "bob_alpha", "bob_phi", "last_alpha", "last_phi")]
    alice = [[Parameter(f"alice{g:02d}_{n}") for n in ("alpha", "phi")] for g in range(len(paths))]
    c = QuantumCircuit(QuantumRegister(qubits, "q"), ClassicalRegister(len(paths) * repeats, "b"), ClassicalRegister(len(paths), "a"))

    def turn(q, alpha, phi):
        c.rz(alpha, q)
        c.sx(q)
        c.rz(phi, q)
        c.sx(q)

    def turn_alice():
        for path, phases in zip(paths, alice):
            turn(path[0], *phases)

    for r in range(repeats):
        last, before = r == repeats - 1, early(r)
        for _ in range(2):
            c.reset(used)
            c.barrier(used)
        for path in paths:
            m = len(path) // 2
            c.sx(path[m])
            c.rz(common[0], path[m])
            c.sx(path[m])
            c.rz(common[1], path[m])
            cx(c, path[m], path[m + 1])
            for q in (path[m], path[m + 1]):                                                 # the position of birth: rz(pi) sx rz(pi + angle) sx turns by the angle about y
                c.sx(q)
                c.rz(common[2], q)
                c.sx(q)
                c.rz(math.pi, q)
            for x, y in [*zip(path[m + 1:], path[m + 2:]), *zip(path[m::-1], path[m - 1::-1])]:
                cx(c, x, y)
                cx(c, y, x)
        c.barrier(used)                                                                      # the pairs are linked and separate from here on
        if not before:
            turn_alice()
        for path in paths:
            turn(path[-1], *(common[5:7] if last else common[3:5]))
        c.barrier(used)
        if measure:
            for g, path in enumerate(paths):
                c.measure(path[-1], c.cregs[0][g * repeats + r])
                if last:
                    c.measure(path[0], c.cregs[1][g])
            c.barrier(used)
        if before:
            turn_alice()
            c.barrier(used)
    return c, common + [p for row in alice for p in row]


def values(plan: dict, job: int) -> np.ndarray:
    """[slot, parameter]"""
    turn, rows = np.array([response.phases(a) for a in AXIS]), []
    for (k, birth, last), t in zip(plan["kind"][job], plan["turn"][job]):
        rows.append([*source(plan["links"][k]), math.pi * (1 + birth / 2), *turn[birth], *turn[last], *turn[np.array(t)].ravel()])
    return np.array(rows)


# ====================================================================== records
def summarise(z: np.ndarray) -> np.ndarray:
    """z [run, pair] = +1 / -1 -> mean of z_g z_h; the diagonal holds the mean of z_g."""
    out = (z.T @ z) / len(z)
    np.fill_diagonal(out, z.mean(0))
    return out


def reduce(b: np.ndarray, a: np.ndarray, pairs: int, repeats: int = REPEATS) -> dict:
    """BitArray data [slot, round, byte]"""
    bits = keyed.unpack(b, pairs * repeats).reshape(*b.shape[:2], pairs, repeats)
    z = 1 - 2 * bits.transpose(0, 1, 3, 2).astype(np.float32)
    alice = 1 - 2 * keyed.unpack(a, pairs).astype(np.float32)
    after, birth = groups(repeats)
    return {"after": np.array([summarise(x[:, after].reshape(-1, pairs)) for x in z]), "birth": np.array([summarise(x[:, birth].reshape(-1, pairs)) for x in z]),
            "link": (alice * z[:, :, -1]).mean(1), "runs": np.array(b.shape[1] * (repeats - 1)), "rounds": np.array(b.shape[1])}


# ====================================================================== analysis
def linked(plan: dict, data: list[dict], jobs: list[int]) -> list[list[dict]]:
    """[link][pair]: |E(z, z)| + |E(x, x)| from the last repetition, directions counted from the position of birth"""
    kind, turn, e = np.concatenate([plan["kind"][j] for j in jobs]), np.concatenate([plan["turn"][j] for j in jobs]), np.concatenate([d["link"] for d in data])
    rounds, out = int(data[0]["rounds"]), []
    for k in range(len(LINKS)):
        row = []
        for g in range(turn.shape[1]):
            m = (kind[:, 0] == k) & (kind[:, 2] == turn[:, g])
            v = [e[m & ((kind[:, 1] == kind[:, 2]) == along), g] for along in (True, False)]
            mean = [float(x.mean()) for x in v]
            row.append({"witness": abs(mean[0]) + abs(mean[1]), "se": math.sqrt(sum((1 - q ** 2) / (len(x) * rounds) for q, x in zip(mean, v)))})
        out.append(row)
    return out


def strata(plan: dict, jobs: list[int], k: int, birth: int) -> list[tuple[int, np.ndarray]]:
    """(number of the data set, slots) of the same kind"""
    return [(n, np.nonzero((np.array(plan["kind"][j]) == (k, birth, last)).all(1))[0]) for n, j in enumerate(jobs) for last in (0, 1)]


def effects(y: np.ndarray, s: np.ndarray, first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """y [slot, couple], s [slot, pair] = +1 hit / -1 miss: effect of a single A [2 couples] and of both together [couple] on the share of agreement"""
    m = s.T @ y / len(y)
    c = np.arange(y.shape[1])
    return np.concatenate([m[first, c], m[second, c]]), (s[:, first] * s[:, second] * y).mean(0)


def test(plan: dict, data: list[dict], jobs: list[int], pairs: list[int], links, which: str = "after", draws: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    first, second = np.array(list(combinations(range(len(pairs)), 2))).T
    table = []                                                                                # [link][draw, question, 4]; draw 0 is the real order; questions: hit minus miss, 90 degrees minus 0
    for k in links:
        y, s = [[], []], [[], []]
        for birth in (0, 1):
            for n, m in strata(plan, jobs, k, birth):
                v = data[n][which][np.ix_(m, pairs, pairs)][:, first, second]
                y[birth].append(v - v.mean(0))
                s[birth].append(np.where(np.array(plan["turn"][jobs[n]])[np.ix_(m, pairs)] == birth, 1.0, -1.0))
        joined, rows = [np.concatenate(v) for v in y], []
        for draw in range(draws + 1):
            (one0, both0), (one1, both1) = (effects(joined[b], np.concatenate([x if draw == 0 else rng.permuted(x, axis=0) for x in s[b]]), first, second) for b in (0, 1))
            rows.append([[f(v) for v in ((sign * one0 + one1) / 2, (sign * both0 + both1) / 2) for f in (lambda v: (v ** 2).sum(), np.mean)] for sign in (1, -1)])
        table.append(rows)
    every = np.array(table)                                                                   # [link, draw, question, 4]: the real order is standardised together with the draws, which keeps the test exact
    real, sd = every[:, 0], every.std(1)
    z = (every - every.mean(1, keepdims=True)) / np.where(sd > 1e-15, sd, np.inf)[:, None]      # no scatter at all (ideal unlinked particles): nothing to say
    z[..., 1::2] = np.abs(z[..., 1::2])
    largest = z.max((0, 3))                                                                   # [draw, question]
    p = np.minimum(1, 2 * (largest >= largest[0]).mean(0))
    return {name: {"p": float(p[i]), "places": [{"link": LINKS[k], "one": [float(real[n, i, 1]), float(sd[n, i, 1])], "both": [float(real[n, i, 3]), float(sd[n, i, 3])]} for n, k in enumerate(links)]}
            for i, name in enumerate(("match", "turn"))}


def shares(plan: dict, data: list[dict], jobs: list[int], pairs: list[int], k: int) -> dict:
    """Share of B1 = B2 at birth and after the turn, by the number of A that hit the position of birth"""
    total, n, birth, change = np.zeros(3), np.zeros(3), [], []
    first, second = np.array(list(combinations(pairs, 2))).T
    for b in (0, 1):
        for i, m in strata(plan, jobs, k, b):
            hit = (np.array(plan["turn"][jobs[i]])[m] == b).astype(int)
            hits, after, at = hit[:, first] + hit[:, second], (1 + data[i]["after"][m][:, first, second]) / 2, (1 + data[i]["birth"][m][:, first, second]) / 2
            for h in range(3):
                total[h] += after[hits == h].sum()
                n[h] += (hits == h).sum()
            birth += list(at.mean(1))
            change += list((after - at).mean(1))
    return {"birth": float(np.mean(birth)), "after": [float(v) for v in total / n], "change": [float(np.mean(change)), float(np.std(change, ddof=1) / math.sqrt(len(change)))]}


def table(plan: dict, data: list[dict], jobs: list[int], pairs: list[int]) -> list[dict]:
    """What a law has to explain, one row for every link, position of birth and time of reading: mean of B (+1 / -1) of every pair by the position of its own A, and for every combination of positions of two A
    the mean product B1 B2 and its excess over the product of the means, that is a link between B1 and B2 beyond their common tilt. Every number with its standard error from the scatter of the slots."""
    first, second = np.array(list(combinations(pairs, 2))).T
    number, out = (lambda v: [float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(len(v)))]), []
    for k, birth, which in ((k, b, w) for k in range(len(LINKS)) for b in (0, 1) for w in ("birth", "after")):
        product, turn = (np.concatenate([x[m] for x, m in ((f(i), m) for i, m in strata(plan, jobs, k, birth))]) for f in (lambda i: data[i][which], lambda i: np.array(plan["turn"][jobs[i]])))
        mean, both = np.diagonal(product, axis1=1, axis2=2), product[:, first, second]
        excess, kind = both - mean[:, first] * mean[:, second], turn[:, first] + turn[:, second]
        rows = [(kind == n, name) for n, name in ((0, "both 0"), (1, "one 90"), (2, "both 90"))]
        out.append({"link": LINKS[k], "birth": 90 * birth, "reading": which, "mean_B": [[number(mean[turn[:, g] == a, g]) for a in (0, 1)] for g in pairs],
                    **{label: {name: number([v[m].mean() for v, m in zip(x, use) if m.any()]) for use, name in rows} for label, x in (("product", both), ("excess", excess))}, "excess_all": number(excess.mean(1))})
    return out


def analyse(plan: dict, data: list[dict], jobs: list[int], draws: int = 2000) -> dict:
    if planning.digest(plan) != plan["sha256"]:
        raise ValueError("the plan was changed after it had been made")
    w = linked(plan, data, jobs)
    good = [g for g in range(len(plan["paths"])) if all(w[k][g]["witness"] - 2 * w[k][g]["se"] > 1 for k in (1, 2))]
    out = {"link": w, "linked": good, "runs_per_pair": int(sum(d["runs"] for d in data) * SLOTS)}
    if len(good) < 2:
        return {**out, "verdict": "no linked pairs"}
    out["partly linked"] = test(plan, data, jobs, good, (1, 2), "after", draws)
    out["not linked"] = test(plan, data, jobs, good, (0,), "after", draws, 1)
    out["before the turn"] = test(plan, data, jobs, good, (1, 2), "birth", draws, 2)
    out["shares"] = {f"{LINKS[k]:g}": shares(plan, data, jobs, good, k) for k in range(3)}
    out["table"] = table(plan, data, jobs, good)
    heard = {name: {q for q in ("match", "turn") if out[name][q]["p"] < ALPHA} for name in ("partly linked", "not linked", "before the turn")}
    if not heard["partly linked"]:
        out["verdict"] = "nothing"
    elif heard["not linked"] or heard["before the turn"]:
        out["verdict"] = "crosstalk"
    else:
        out["verdict"] = "match" if heard["partly linked"] == {"match"} else "turn"
    return out


TEXT = {"nothing": "Совпадение Б1 и Б2 НЕ меняется, когда А1 и А2 поворачивают в положение рождения или мимо.",
        "crosstalk": "Совпадение Б1 и Б2 меняется, но сигнал есть и в контроле: это помеха чипа.",
        "match": "Совпадение Б1 и Б2 меняется, когда А попадают в положение рождения; контроли молчат. НЕОБЪЯСНЁННЫЙ СИГНАЛ, ещё не открытие: повторить на других кубитах и другой машине.",
        "turn": "Совпадение Б1 и Б2 меняется, но зависит и от самого поворота А, а не только от попадания; контроли молчат. НЕОБЪЯСНЁННЫЙ СИГНАЛ, ещё не открытие: вероятна помеха чипа, нужна отдельная проверка.",
        "no linked pairs": "Связь не подтверждена, проверка невозможна."}


def report(plan: dict, r: dict) -> str:
    L = [f"Опыт {plan['name']} на {plan['device']}: измерений второй частицы на пару {r['runs_per_pair']}, из них при рождении {r['runs_per_pair'] * len(groups()[1]) // (REPEATS - 1)}.", "", TEXT[r["verdict"]], "", f"Частичная связь подтверждена у {len(r['linked'])} пар из {len(plan['paths'])} (сумма двух корреляций больше 1):"]
    L += [f"  кубиты {p[0]}–{p[-1]}: " + ", ".join(f"{r['link'][k][g]['witness']:.2f} ± {r['link'][k][g]['se']:.2f}" for k in (1, 2)) + ("" if g in r["linked"] else "   НЕ зачтена") for g, p in enumerate(plan["paths"])]
    if "shares" in r:
        L += ["", "Как часто Б1 = Б2, %:", f"  {'доля |11> в паре':<19}{'при рождении':<15}{'обе А мимо':<13}{'одна попала':<14}{'обе попали':<13}после поворота минус при рождении"]
        for q, v in r["shares"].items():
            L.append(f"  {float(q):<19.2f}{100 * v['birth']:<15.2f}{100 * v['after'][0]:<13.2f}{100 * v['after'][1]:<14.2f}{100 * v['after'][2]:<13.2f}{100 * v['change'][0]:+.3f} ± {100 * v['change'][1]:.3f}")
        L += ["", "Согласие Б1 и Б2 сверх общего перекоса, % (для сведения, вывод от него не зависит; 0 = между собой Б1 и Б2 не связаны):"]
        for q in LINKS:
            v = {w: [i["excess_all"] for i in r["table"] if i["link"] == q and i["reading"] == w] for w in ("birth", "after")}
            L.append(f"  |11> {q:.2f}: " + ", ".join(f"{label} {50 * np.mean([x[0] for x in v[w]]):+.3f} ± {50 * math.hypot(*(x[1] for x in v[w])) / 2:.3f}" for w, label in (("birth", "при рождении"), ("after", "после поворота"))))
        for name, label in (("partly linked", "Частично связанные пары"), ("not linked", "Контроль 1, несвязанные пары"), ("before the turn", "Контроль 2, Б прочитана до поворота А")):
            L += ["", f"{label} (порог p < {ALPHA}):"]
            for question, what in (("match", "попадание в положение рождения вместо промаха"), ("turn", "сам поворот, 90° вместо 0°")):
                L.append(f"  {what}: p = {r[name][question]['p']:.3g}")
                L += [f"    |11> {q['link']:.2f}: одна А меняет совпадение на {100 * q['one'][0]:+.3f} ± {100 * q['one'][1]:.3f} %, совместно {100 * q['both'][0]:+.3f} ± {100 * q['both'][1]:.3f} %" for q in r[name][question]["places"]]
    return "\n".join(L)


# ====================================================================== simulation
def exact(plan: dict, device=None) -> np.ndarray:
    """P(A, B) [pair, link, position of birth, turn of A, direction of B, A, B] of the real circuit with one repetition, with the gate and reading errors of a processor model"""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel

    noise = NoiseModel.from_backend(device) if device else None
    sim, circuits = AerSimulator(method="density_matrix", noise_model=noise), []
    reading = {e["gate_qubits"][0][0]: np.array(e["probabilities"]) for e in noise.to_dict()["errors"] if e["type"] == "roerror"} if noise else {}
    turn = [response.phases(a) for a in AXIS]
    for path in plan["paths"]:
        c, par = build({"paths": [path]}, max(path) + 1, 1, measure=False)
        c.save_probabilities([path[0], path[-1]], label="p")
        circuits += [c.assign_parameters(dict(zip(par, (*source(q), math.pi * (1 + birth / 2), *turn[b], *turn[b], *turn[a]))), strict=False) for q in LINKS for birth in (0, 1) for a in (0, 1) for b in (0, 1)]
    r = sim.run(circuits, shots=1).result()
    if not r.success:
        raise SystemExit(r.status)
    p = np.array([r.data(k)["p"].reshape(2, 2).T for k in range(len(circuits))]).reshape(len(plan["paths"]), len(LINKS), 2, 2, 2, 2, 2)
    return np.stack([np.einsum("...xy,xu,yv->...uv", x, *(reading.get(q, np.eye(2)) for q in (path[0], path[-1]))) for x, path in zip(p, plan["paths"])])


def draw(plan: dict, prob: np.ndarray, job: int, rng, effect: str = "none", size: float = 0.0) -> dict:
    """``effect``: after the turn B = 0 becomes rarer by ``size``: 'match' if there is a link and its own A hits the position of birth, 'turn' if there is a link and A is turned to 90 degrees,
    'crosstalk' if A is turned to 90 degrees, with or without a link."""
    kind, turn = np.array(plan["kind"][job]), np.array(plan["turn"][job])
    n, g, out = [plan["rounds"] * len(v) for v in groups()], np.arange(turn.shape[1]), {"after": [], "birth": [], "link": []}
    for (k, birth, last), t in zip(kind, turn):
        zero = prob[g, k, birth, t, birth][..., 0].sum(-1)
        change = size * {"none": 0 * t, "match": (k > 0) * (t == birth), "turn": (k > 0) * t, "crosstalk": t}[effect]
        for name, runs, share in (("after", n[0], zero - change), ("birth", n[1], zero)):
            out[name].append(summarise(np.where(rng.random((runs, len(t))) < share, 1, -1).astype(np.float32)))
        p = prob[g, k, birth, t, last]
        e = p[:, 0, 0] + p[:, 1, 1] - p[:, 0, 1] - p[:, 1, 0]
        out["link"].append(2 * rng.binomial(plan["rounds"], np.clip((1 + e) / 2, 0, 1)) / plan["rounds"] - 1)
    return {**{k: np.array(v) for k, v in out.items()}, "runs": np.array(sum(n)), "rounds": np.array(plan["rounds"])}


# ====================================================================== commands
def files(name: str):
    folder, plan = program.load(name)
    if plan.get("kind_of_plan") != "partial, born in a position":
        raise SystemExit("Это план другого опыта.")
    f = folder / "jobs.json"
    return folder, plan, json.loads(f.read_text()) if f.exists() else {}


def cmd_plan(a) -> None:
    if (program.ROOT / a.name).exists():
        raise SystemExit("Опыт с таким именем уже есть. Выберите другое имя.")
    backend, paths, _ = keyed.choose(a.device, a.pairs)
    circuit, _ = build({"paths": paths}, backend.num_qubits)
    slot = circuit.estimate_duration(backend.target, unit="s") + PAUSE
    rounds = int((a.seconds / a.jobs - OVERHEAD) / slot / SLOTS)
    if rounds < 10:
        raise SystemExit("Слишком мало времени.")
    plan = make(a.name, a.device, paths, a.jobs, rounds, a.seed if a.seed is not None else secrets.randbits(63))
    plan["job_seconds"] = rounds * slot * SLOTS + OVERHEAD
    plan["sha256"] = planning.digest(plan)
    keyed.store(plan)
    print(f"План {a.name}: {len(paths)} пар ({len(paths) * (len(paths) - 1) // 2} сочетаний Б1–Б2): " + ", ".join(f"{p[0]}–{p[-1]}" for p in paths))
    print(f"Заданий {a.jobs}: {SLOTS} промежутков по {1e6 * slot:.0f} мкс × {rounds} кругов × {REPEATS} повторов; процессор {a.jobs * plan['job_seconds']:.1f} с.")
    print(f"Измерений на пару: {a.jobs * SLOTS * rounds * (REPEATS - 1)}. SHA-256 плана: {plan['sha256']}")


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
    if sent:
        raise SystemExit("Уже отправлено.")
    s = keyed.allowed(plan["job_seconds"] * plan["jobs"], plan["jobs"], plan["device"])
    backend = s.backend(plan["device"])
    circuit, par = build(plan, backend.num_qubits)
    for j in range(plan["jobs"]):
        sampler = SamplerV2(mode=backend)
        o = sampler.options
        o.execution.rep_delay, o.execution.init_qubits, o.dynamical_decoupling.enable = PAUSE, False, False
        o.twirling.enable_gates = o.twirling.enable_measure = False
        o.max_execution_time = math.ceil(plan["job_seconds"] * 1.1)
        table = keyed.bind(circuit, par, values(plan, j))
        journal.before_sending(folder, str(j), backend, circuit, table, keyed.settings(o), plan["rounds"])
        job = sampler.run([(circuit, table, plan["rounds"])])
        sent[str(j)] = {"id": job.job_id()}
        (folder / "jobs.json").write_text(json.dumps(sent, indent=1))
        journal.write(folder, "sent", job=str(j))
        print(f"задание {j}: {job.job_id()}")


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


def cmd_analyse(a) -> None:
    folder, plan, sent = files(a.name)
    if not sent or not all("used" in r or "failed" in r for r in sent.values()) or not any("used" in r for r in sent.values()):
        raise SystemExit("Итог считается один раз, когда готовы все задания.")
    jobs = [int(k) for k, r in sent.items() if "used" in r]
    r = analyse(plan, [reduce(**dict(np.load(folder / f"raw_{j}.npz")), pairs=len(plan["paths"])) for j in jobs], jobs)
    (folder / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    (folder / "result.txt").write_text(report(plan, r), encoding="utf-8")
    journal.write(folder, "result", ["result.json", "result.txt"], jobs=jobs)
    print(report(plan, r))


def cmd_again(a) -> None:
    """The result once more from published records; needs only numpy"""
    folder = Path(a.name)
    plan, old = (json.loads((folder / f).read_text(encoding="utf-8")) for f in ("plan.json", "result.json"))
    jobs = [j for j in range(plan["jobs"]) if (folder / f"raw_{j}.npz").exists()]
    r = json.loads(json.dumps(analyse(plan, [reduce(**dict(np.load(folder / f"raw_{j}.npz")), pairs=len(plan["paths"])) for j in jobs], jobs)))
    same = r["verdict"] == old["verdict"] and all(math.isclose(r[k][q]["p"], old[k][q]["p"], abs_tol=0.002) for k in ("partly linked", "not linked", "before the turn") for q in ("match", "turn"))
    print(report(plan, r) + ("\n\nПересчёт совпал с опубликованным итогом." if same else "\n\nПересчёт НЕ совпал с опубликованным итогом."))
    raise SystemExit(not same)


def main() -> None:
    p = argparse.ArgumentParser(prog="holo_quant.qhkc_ibm.partial", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="command", required=True)
    q = s.add_parser("plan")
    q.add_argument("name")
    q.add_argument("--device", required=True)
    q.add_argument("--pairs", type=int, default=14)
    q.add_argument("--jobs", type=int, default=1)
    q.add_argument("--seconds", type=float, default=6.5, help="время процессора на весь опыт")
    q.add_argument("--seed", type=int)
    q.set_defaults(run=cmd_plan)
    q = s.add_parser("simulate")
    q.add_argument("name")
    q.add_argument("--test", choices=("none", "match", "turn", "crosstalk"), default="none")
    q.add_argument("--size", type=float, default=0.005)
    q.add_argument("--seed", type=int, default=1)
    q.set_defaults(run=cmd_simulate)
    for name, f in (("submit", cmd_submit), ("fetch", cmd_fetch), ("analyse", cmd_analyse), ("again", cmd_again)):
        q = s.add_parser(name)
        q.add_argument("name")
        q.set_defaults(run=f)
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a.run(a)


if __name__ == "__main__":
    main()
