"""Do two SECOND particles, B1 and B2 of different pairs, agree with each other, and does their agreement depend on what is done to the first particles A1 and A2? Records of opyt1; exploratory.

    python -m holo_quant.qhkc_ibm.between NAME --out reports/QHKC_ibm/NAME_between

All pairs of a circuit are measured in the same run, so every two of the 10 pairs give one more observable: the correlation of B1 and B2 over the 2240 runs of a circuit.

    coupled      is there any correlation of B1 and B2, whatever is done to A1 and A2?          (a coupling of the qubits by the chip would show here)
    controlled   does the correlation change with the setting of A1, of A2, or of both together?  <- the question

Each is asked separately for the four combinations of B's own directions, because the sign of an effect may depend on them. Used: circuits in which both pairs are in the same arm.

Rules, fixed before the records are opened: chi-square over all couples of pairs and chi-square of their mean, p = 2 x the smaller; a candidate is p < 0.01. It would need a new run. Controls with
the same rules: both pairs without entanglement; settings of A taken from another job. Proof that the method sees a correlation where there is one: A and B of the same pair when both are measured.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from . import __main__ as program
from .plan import ALPHA, ARMS


def correlations(bits: np.ndarray) -> np.ndarray:
    """bits [circuit, pair, run] -> [circuit, pair, pair]; variance 1 / (runs - 1) for independent particles."""
    x = bits.astype(np.float32)
    x -= x.mean(-1, keepdims=True)
    x /= np.maximum(np.sqrt((x ** 2).sum(-1, keepdims=True)), 1e-9)
    return x @ x.transpose(0, 2, 1)


def couple(c: np.ndarray, order: np.ndarray, foreign: np.ndarray, g: int, h: int, arm: str, runs: int):
    """Estimates for one couple of pairs: mean [4] and effects of A1, A2 and both [4, 3] with their variances, one row per combination of B's directions."""
    k = ARMS.index(arm)
    use = (order[..., g, 0] == k) & (order[..., h, 0] == k)
    y, own = c[..., g, h][use], (order[..., g, 1] // 2 + 2 * (order[..., h, 1] // 2))[use]
    s, t = (1.0 - 2 * (foreign[..., q, 1] % 2)[use] for q in (g, h))
    rows = []
    for b in range(4):
        m = own == b
        x = np.column_stack([np.ones(m.sum()), s[m], t[m], s[m] * t[m]])
        if len(x) < 5 or np.linalg.matrix_rank(x) < 4:
            return None
        inv = np.linalg.inv(x.T @ x)
        rows.append((inv @ x.T @ y[m], np.diag(inv) / (runs - 1)))
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


def judge(value: np.ndarray, var: np.ndarray) -> dict:
    """[couple, place]"""
    mean, err = value.mean(0), np.sqrt(var.sum(0)) / len(value)
    p = [float(chi2.sf((value ** 2 / var).sum(), value.size)), float(chi2.sf((mean ** 2 / err ** 2).sum(), mean.size))]
    return {"p": min(1.0, 2 * min(p)), "p_each": p[0], "p_together": p[1], "mean": mean.tolist(), "se": err.tolist(), "largest": float(np.abs(value / np.sqrt(var)).max()), "places": int(value.size)}


def search(c: np.ndarray, order: np.ndarray, runs: int, arm: str = "silent", sham: bool = False) -> dict:
    """c [job, circuit, pair, pair], order [job, circuit, pair, (arm, i)]"""
    found = [couple(c, order, np.roll(order, 1, axis=0) if sham else order, g, h, arm, runs) for g, h in combinations(range(order.shape[2]), 2)]
    found = [f for f in found if f is not None]
    e, v = np.array([f[0] for f in found]), np.array([f[1] for f in found])
    return {"couples": len(found), "coupled": judge(e[:, :, 0], v[:, :, 0]), "controlled": judge(e[:, :, 1:].reshape(len(e), -1), v[:, :, 1:].reshape(len(e), -1))}


def inside(runs_: list[np.ndarray], order: np.ndarray) -> list[list[float]]:
    """Correlation of A and B of the same pair, both measured: [direction of B][setting of A]"""
    out = np.zeros((2, 2))
    n = np.zeros((2, 2))
    for r, o in zip(runs_, order):
        a, b = (r & 1).astype(np.float32), (r >> 1).astype(np.float32)
        q = ((a - a.mean(-1, keepdims=True)) * (b - b.mean(-1, keepdims=True))).mean(-1) / np.maximum(a.std(-1) * b.std(-1), 1e-9)
        for i in range(4):
            m = (o[..., 0] == ARMS.index("both")) & (o[..., 1] == i)
            out[i // 2, i % 2] += q[m].sum()
            n[i // 2, i % 2] += m.sum()
    return (out / n).tolist()


def report(r: dict) -> str:
    q = r["silent"]
    where = max(range(12), key=lambda k: abs(q["controlled"]["mean"][k] / q["controlled"]["se"][k]))
    L = [("Есть кандидат: согласие вторых частиц зависит от действий с первыми. ЕЩЁ НЕ находка: нужен новый запуск." if q["controlled"]["p"] < ALPHA else
          "Согласие двух вторых частиц НЕ зависит от того, что делают с первыми."), "",
         f"Сочетаний «вторая частица одной пары и вторая частица другой»: {q['couples']}.",
         f"Меняется ли их корреляция от действий с первыми: p = {q['controlled']['p']:.3g} (порог {ALPHA}); наибольшее среднее изменение {100 * q['controlled']['mean'][where]:+.3f} ± {100 * q['controlled']['se'][where]:.3f} %",
         f"Есть ли между ними корреляция вообще: p = {q['coupled']['p']:.3g}; средняя " + ", ".join(f"{100 * m:+.3f}" for m in q["coupled"]["mean"]) + f" ± {100 * max(q['coupled']['se']):.3f} % (четыре сочетания направлений)", "",
         "Контроли по тем же правилам (меняется ли корреляция):", f"  пары без запутанности: p = {r['product']['controlled']['p']:.3g}", f"  настройки чужого задания: p = {r['sham']['controlled']['p']:.3g}", "",
         "Проверка метода: корреляция первой и второй частицы ВНУТРИ пары, когда измеряют обе:"]
    L += [f"  направление второй {b + 1}: при повороте 1 {100 * v[0]:+.1f} %, при повороте 2 {100 * v[1]:+.1f} %" for b, v in enumerate(r["inside"])]
    return "\n".join(L)


def run(name: str, out: Path) -> None:
    folder, plan = program.load(name)
    if out.exists():
        raise SystemExit("Отчёт уже есть и не перезаписывается.")
    jobs = [j for j in range(len(plan["order"])) if (folder / f"runs_{j}.npz").exists()]
    data = [np.load(folder / f"runs_{j}.npz")["runs"] for j in jobs]
    order = np.array([plan["order"][j] for j in jobs]).transpose(0, 2, 1, 3)
    c = np.array([correlations(d >> 1) for d in data])
    r = {"silent": search(c, order, plan["shots"]), "product": search(c, order, plan["shots"], "product"), "sham": search(c, order, plan["shots"], sham=True), "inside": inside(data, order)}
    out.mkdir(parents=True)
    (out / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
    (out / "report.txt").write_text(report(r) + "\n", encoding="utf-8", newline="\n")
    print(report(r))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.name, a.out)
