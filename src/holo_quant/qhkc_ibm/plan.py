"""Own experiment on an IBM processor: choice of qubits, random plan, analysis. NumPy / SciPy only; Qiskit is used by circuits.py and __main__.py.

Every pair gets its own random order of cells (arm, setting i = a + 2 b) in every job:

    silent       entangled; A is transformed (phase a) and NOT measured; B is measured in basis b            <- the question
    product      the same pulses except one on the source qubit, so no entanglement arises; A not measured   <- crosstalk on the chip
    both         entangled, both measured                                                                    <- is there entanglement? (CHSH)
    calibration  A, B prepared in 00, 01, 10, 11, both measured                                              <- reading errors

Rules fixed before any run: a pair counts if its CHSH value exceeds 2 by three standard errors; an arm is heard if the chi-square of all counted pairs has p < ALPHA.

A reading error that depends on A's outcome cannot act in ``silent``: A has no outcome there.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2, ncx2

from .study import contrast

ARMS = ("silent", "product", "both", "calibration")
PER_JOB = {"silent": 80, "product": 40, "both": 28, "calibration": 12}                     # circuits of a pair in one job
ALPHA = 0.01
ANGLE_A, ANGLE_B = (0.0, math.pi / 2), (-math.pi / 4, math.pi / 4)                         # E(a, b) = -cos(A + B): CHSH value 2 sqrt 2


# ====================================================================== before the run
def choose_paths(edges, cost: dict, wanted: int, steps: int = 4) -> list[list[int]]:
    """Cheapest chains A ... B of ``steps`` couplings (their true distance), not touching one another. cost: qubit -> error."""
    near: dict = {}
    for a, b in edges:
        near.setdefault(a, set()).add(b)
        near.setdefault(b, set()).add(a)

    def far(a: int) -> dict:
        d, front = {a: 0}, [a]
        while front:
            front = [y for x in front for y in near[x] if y not in d and not d.update({y: d[x] + 1})]
        return d

    found, stack = [], [[q] for q in near]
    while stack:
        p = stack.pop()
        if len(p) == steps + 1:
            if p[0] < p[-1] and far(p[0])[p[-1]] == steps:
                found.append(p)
            continue
        stack += [p + [y] for y in near[p[-1]] if y not in p]
    chosen, blocked = [], set()
    for p in sorted(found, key=lambda p: (sum(cost.get(q, 1.0) for q in p), p)):
        if len(chosen) < wanted and not blocked & set(p):
            chosen.append(p)
            blocked |= set(p) | {y for q in p for y in near[q]}
    return chosen


def seconds(circuits: int, shots: int, rep_delay: float, overhead: float = 2.0, length: float = 6e-6) -> float:
    """IBM's rule: overhead per job + (rep_delay + circuit length) x executions."""
    return overhead + circuits * shots * (rep_delay + length)


def make(name: str, device: str, paths, jobs: int, shots: int, rep_delay: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    cells = np.array([(ARMS.index(a), i) for a, n in PER_JOB.items() for i in range(4) for _ in range(n // 4)])
    order = [[cells[rng.permutation(len(cells))].tolist() for _ in paths] for _ in range(jobs)]          # [job][pair][circuit] = arm, i
    body = {"name": name, "device": device, "paths": [list(map(int, p)) for p in paths], "shots": shots, "rep_delay": rep_delay, "seed": seed, "order": order}
    return {**body, "sha256": digest(body)}


def digest(body: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in body.items() if k != "sha256"}, sort_keys=True).encode()).hexdigest()


def cell(plan: dict, job: int, circuit: int, pair: int) -> tuple[str, int, int]:
    arm, i = plan["order"][job][pair][circuit]
    return ARMS[arm], i % 2, i // 2


# ====================================================================== after the run
def limit(value: float, dof: int, typical: float, level: float = 0.95) -> float:
    """Upper bound on the root mean square shift compatible with a chi-square sum."""
    f = lambda lam: ncx2.cdf(value, dof, lam) - (1 - level)                                # noqa: E731
    return typical * math.sqrt(brentq(f, 1e-9, 1e7) / dof) if chi2.cdf(value, dof) > 1 - level else 0.0


def listen(zeros, own, speaker) -> dict:
    """B's shift for either own basis, per pair, and all pairs together; the same with the settings of another job as a sham."""
    pairs = [contrast(x, o, s) for x, o, s in zip(zeros, own, speaker)]
    total = sum(float((d ** 2 / v).sum()) for d, v in pairs)
    sham = sum(float((d ** 2 / v).sum()) for d, v in (contrast(x, o, np.roll(s, 1, axis=0)) for x, o, s in zip(zeros, own, speaker)))
    dof, typical = 2 * len(pairs), math.sqrt(float(np.mean([v for _, v in pairs])))
    return {"pairs": [{"shift": d.tolist(), "se": np.sqrt(v).tolist(), "p": float(chi2.sf((d ** 2 / v).sum(), 2))} for d, v in pairs], "chi2": total, "dof": dof,
            "p": float(chi2.sf(total, dof)), "p_sham": float(chi2.sf(sham, dof)),
            "size": typical * math.sqrt(max(total - dof, 0) / dof), "limit": limit(total, dof, typical)}


def analyse(plan: dict, counts: np.ndarray, jobs: list[int], only_chsh: bool = False) -> dict:
    """counts[job, circuit, pair, A, B]; without a measurement of A its bit is 0."""
    if digest(plan) != plan["sha256"]:
        raise ValueError("the plan was changed after it had been made")
    order = np.array([plan["order"][j] for j in jobs]).transpose(0, 2, 1, 3)                 # job, circuit, pair, (arm, i)
    n_pairs, shots = order.shape[2], counts.sum((-1, -2))
    if not np.all(shots == plan["shots"]):
        raise ValueError("unexpected number of shots")
    p = counts / plan["shots"]

    def take(arm: str, x: np.ndarray, g: int) -> np.ndarray:
        m = order[:, :, g, 0] == ARMS.index(arm)
        return x[:, :, g][m].reshape(len(jobs), -1)

    i = order[..., 1]
    b_zero, a_zero = p[..., :, 0].sum(-1), p[..., 0, :].sum(-1)
    corr = p[..., 0, 0] + p[..., 1, 1] - p[..., 0, 1] - p[..., 1, 0]
    chsh = []
    for g in range(n_pairs):
        e, s = take("both", corr, g), take("both", i, g)
        mean = np.array([e[s == k].mean() for k in range(4)])
        se = math.sqrt(sum(e[s == k].var(ddof=1) / (s == k).sum() for k in range(4)))
        chsh.append({"E": mean.tolist(), "S": float(abs(mean[0] + mean[1] + mean[2] - mean[3])), "se": se})
    if only_chsh:
        return {"chsh": chsh}
    good = [g for g in range(n_pairs) if chsh[g]["S"] - 3 * chsh[g]["se"] > 2]
    heard = {}
    for arm in ("silent", "product", "both"):
        s = [take(arm, i, g) for g in good]
        heard[arm] = listen([take(arm, b_zero, g) for g in good], [v // 2 for v in s], [v % 2 for v in s]) if good else None
    reading = []
    for g in range(n_pairs):
        m = order[:, :, g, 0] == ARMS.index("calibration")
        reading.append([[float(b_zero[:, :, g][m & (i[:, :, g] == a + 2 * b)].mean()) for b in (0, 1)] for a in (0, 1)])       # P(read B = 0 | A = a, B = b)
    if not good:
        verdict = "no entangled pair"
    elif heard["silent"]["p_sham"] < ALPHA / 10:
        verdict = "check failed"
    elif heard["silent"]["p"] >= ALPHA:
        verdict = "nothing heard"
    elif heard["product"]["p"] < ALPHA:
        verdict = "crosstalk"
    elif heard["product"]["limit"] >= heard["silent"]["size"]:                              # the control could have missed an effect of this size
        verdict = "undecided"
    else:
        verdict = "unexplained"
    return {"entangled": good, "chsh": chsh, "heard": heard, "reading": reading, "a_zero_both": [float(take("both", a_zero, g).mean()) for g in range(n_pairs)], "verdict": verdict,
            "jobs": len(jobs), "shots": int(counts.sum() / n_pairs)}


TEXT = {"no entangled pair": "Запутанность не подтверждена ни у одной пары. Главный вопрос на этих данных не проверяется, нужны другие кубиты.",
        "nothing heard": "Вторая частица НЕ слышит преобразований первой. Передача через запутанность не обнаружена.",
        "crosstalk": "Вторая частица реагирует, но то же видно и без запутанности. Это обычная связь внутри чипа, а не канал через запутанность.",
        "check failed": "Подставное расписание тоже даёт сигнал: ошибка в данных или в программе. Вывод делать нельзя.",
        "undecided": "Вторая частица реагирует слабо. Контроль без запутанности такого же размера сдвиг мог пропустить. Вывода нет, нужно больше запусков.",
        "unexplained": "Вторая частица реагирует, а без запутанности сигнала не видно. Это ЕЩЁ НЕ открытие: взаимодействие кубитов на чипе может действовать на запутанную пару иначе.\n"
                       "Дальше: повторить с новым планом на других кубитах, на большем расстоянии и на другой машине."}


def report(plan: dict, r: dict) -> str:
    L = [f"Опыт {plan['name']} на {plan['device']}: заданий {r['jobs']}, запусков на пару {r['shots']}.", "", TEXT[r["verdict"]], "",
         "Запутанность (неравенство Белла: больше 2 — пара запутана):"]
    L += [f"  кубиты {p[0]}–{p[-1]}: S = {c['S']:.3f} ± {c['se']:.3f}{'' if g in r['entangled'] else '   НЕ зачтена'}" for g, (p, c) in enumerate(zip(plan["paths"], r["chsh"]))]
    names = {"silent": "ГЛАВНОЕ: связь есть, первая частица не измеряется", "product": "без связи, первая частица не измеряется", "both": "связь есть, измеряются обе"}
    for arm, h in r["heard"].items():
        if h:
            L += ["", f"{names[arm]}:", f"  все пары вместе: хи-квадрат {h['chi2']:.1f} на {h['dof']}, p = {h['p']:.3g} (порог {ALPHA}); подставное расписание p = {h['p_sham']:.3g}",
                  f"  средний сдвиг не больше {100 * h['limit']:.3f} % (уровень 95 %)"]
            L += [f"  {plan['paths'][g][-1]} слушает {plan['paths'][g][0]}: " + ", ".join(f"{100 * d:+.3f} ± {100 * e:.3f} %" for d, e in zip(q["shift"], q["se"])) for g, q in zip(r["entangled"], h["pairs"])]
    L += ["", "Чтение: доля нулей второй частицы, если первая в 0 / в 1 (разница — ошибка, зависящая от соседа):"]
    L += [f"  {p[-1]}: приготовлен 0: {q[0][0]:.4f} / {q[1][0]:.4f}; приготовлена 1: {q[0][1]:.4f} / {q[1][1]:.4f}" for p, q in zip(plan["paths"], r["reading"])]
    return "\n".join(L)
