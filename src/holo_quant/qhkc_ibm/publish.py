"""Copies the result of a finished own experiment into reports and draws it: python -m holo_quant.qhkc_ibm.publish NAME (no account needed; job identifiers stay local)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import __main__ as program, rhythm

BLUE, GREY = "#2a78d6", "#8a8a86"


PAIR_WORDS = {"ru": ("{} слушает {}", "сдвиг у второй частицы, %", "Слышит ли вторая частица первую: p = {:.2f}\n(по две настройки на пару, интервалы 95 %)", "частоты Шумана", "посторонние частоты", "частота, Гц",
                     "отклонение от случайного, сигм", "Ритм второй частицы, зависящий от действий с первой"),
              "en": ("{} listens to {}", "shift at the second particle, %", "Does the second particle hear the first? p = {:.2f}\n(two settings per pair, 95 % intervals)", "Schumann frequencies", "foreign frequencies",
                     "frequency, Hz", "deviation from chance, sigma", "Rhythm of the second particle that depends on the first")}


def figure(plan: dict, r: dict, out: Path, language: str = "ru") -> None:
    w = PAIR_WORDS[language]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    rows = [(plan["paths"][g], b, q["shift"][b], q["se"][b]) for g, q in zip(r["entangled"], r["heard"]["silent"]["pairs"]) for b in (0, 1)]
    y = np.arange(len(rows))
    left.axvline(0, color="#c9c8c3", lw=1)
    left.errorbar([100 * x[2] for x in rows], y, xerr=[196 * x[3] for x in rows], fmt="o", color=BLUE, ms=5, lw=1.5)
    left.set_yticks(y[::2] + 0.5, [w[0].format(p[-1], p[0]) for p, *_ in rows[::2]])
    left.invert_yaxis()
    left.set_xlabel(w[1])
    left.set_title(w[2].format(r["heard"]["silent"]["p"]), fontsize=11, loc="left")
    for name, centres, color, label, mark in (("schumann", rhythm.SCHUMANN, BLUE, w[3], "o"), ("comparison", rhythm.COMPARISON, GREY, w[4], "s")):
        q = r["rhythm"][f"silent {name}"]
        right.plot(centres, np.max([q["score"][k] for k in rhythm.KINDS], axis=0), mark, color=color, ms=8, label=f"{label}: p = {q['p']:.2f}")
    right.axhline(0, color="#c9c8c3", lw=1)
    right.set_ylim(-2, 6)
    right.set_xlabel(w[5])
    right.set_ylabel(w[6])
    right.set_title(w[7], fontsize=11, loc="left")
    right.legend(frameon=False, loc="upper right")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def cycle(plan: dict, data: list[dict], pairs: list[int], entangled: int, bins: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """B = 0 along the cycle of A, all pairs shifted to their own beginning, mean of every pair, job and basis removed."""
    rows = []
    for j, d in enumerate(data):
        for g in pairs:
            c = np.array(plan["cells"][j][g])
            length = len(c) // plan.get("cycles", 1)
            where = ((np.arange(len(c)) - plan["begin"][j][g]) % length) * bins // length
            for b in (0, 1):
                m = (c[:, 0] == entangled) & (c[:, 2] == b)
                x = 1 - d["ones"][g, m] / int(d["runs"])
                rows.append([(x - x.mean())[where[m] == k].mean() if (where[m] == k).any() else np.nan for k in range(bins)])
    rows = np.array(rows)
    return np.nanmean(rows, 0), np.nanstd(rows, 0, ddof=1) / np.sqrt((~np.isnan(rows)).sum(0))


WORDS = {"ru": ("связь есть", "связи нет, те же импульсы", "первую преобразуют способом 1", "способом 2", "доля цикла {:.2f} Гц", "отклонение у второй частицы, %",
                "Меняется ли вторая частица в ритме первой (среднее по парам: {}, интервалы 95 %)"),
         "en": ("entangled", "not entangled, same pulses", "first particle: transformation 1", "transformation 2", "part of the {:.2f} Hz cycle", "change at the second particle, %",
                "Does the second particle follow the rhythm of the first? (mean of {} pairs, 95 % intervals)")}


def keyed_figure(plan: dict, r: dict, data: list[dict], out: Path, language: str = "ru") -> None:
    w = WORDS[language]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    ax.axvspan(0, 0.5, color="#f1f0ec", lw=0)
    ax.axhline(0, color="#c9c8c3", lw=1)
    for e, color, label, mark, shift in ((1, BLUE, w[0], "o", -0.006), (0, GREY, w[1], "s", 0.006)):
        y, se = cycle(plan, data, r["entangled"], e)
        x = (np.arange(len(y)) + 0.5) / len(y) + shift
        ax.errorbar(x, 100 * y, yerr=196 * se, fmt=mark, color=color, ms=6, lw=1.5, label=f"{label}: p = {r['silent' if e else 'product']['p']:.2f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.25, 0.25)
    ax.text(0.25, -0.235, w[2], ha="center", color="#52514e", fontsize=9)
    ax.text(0.75, -0.235, w[3], ha="center", color="#52514e", fontsize=9)
    ax.set_xlabel(w[4].format(r["hertz"]))
    ax.set_ylabel(w[5])
    ax.set_title(w[6].format(len(r["entangled"])), fontsize=11, loc="left")
    ax.legend(frameon=False, loc="upper right", ncols=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def keyed_main(folder: Path, plan: dict, out: Path) -> None:
    from . import keyed

    sent = json.loads((folder / "jobs.json").read_text())
    r = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    data = [keyed.reduce(plan, dict(np.load(folder / f"raw_{j}.npz"))) for j in range(plan["jobs"])]
    out.mkdir(parents=True)
    body = {k: plan[k] for k in ("device", "hertz", "paths", "watchmen", "rounds")} | {"plan_sha256": plan["sha256"], "jobs": {k: {a: b for a, b in v.items() if a != "id"} for k, v in sent.items()}, "result": r}
    (out / "result.json").write_text(json.dumps(body, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    (out / "report.txt").write_text((folder / "result.txt").read_text(encoding="utf-8") + f"\n\nSHA-256 плана: {plan['sha256']}\n", encoding="utf-8", newline="\n")
    keyed_figure(plan, r, data, out / "result.png")
    keyed_figure(plan, r, data, out / "result_en.png", "en")


def main(name: str) -> None:
    folder, plan = program.load(name)
    out = Path("reports/QHKC_ibm") / name
    if out.exists():
        raise SystemExit("Отчёт уже есть и не перезаписывается.")
    if "begin" in plan:
        return keyed_main(folder, plan, out)
    r = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True)
    order = json.loads((folder / "order_result.json").read_text(encoding="utf-8")) if (folder / "order_result.json").exists() else None
    jobs = [{k: v for k, v in x.items() if k != "id"} for x in json.loads((folder / "jobs.json").read_text())]
    (out / "result.json").write_text(json.dumps({"device": plan["device"], "paths": plan["paths"], "shots": plan["shots"], "rep_delay": plan["rep_delay"], "plan_sha256": plan["sha256"],
                                                 "jobs": jobs, "order_test": order, "result": r}, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    (out / "report.txt").write_text((folder / "result.txt").read_text(encoding="utf-8") + f"\n\nSHA-256 плана: {plan['sha256']}\n", encoding="utf-8", newline="\n")
    figure(plan, r, out / "result.png")
    figure(plan, r, out / "result_en.png", "en")


if __name__ == "__main__":
    main(sys.argv[1])
