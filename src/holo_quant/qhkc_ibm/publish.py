"""Copies the result of a finished own experiment into reports and draws it: python -m holo_quant.qhkc_ibm.publish NAME (no account needed; job identifiers stay local)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import __main__ as program, rhythm

BLUE, GREY = "#2a78d6", "#8a8a86"


def figure(plan: dict, r: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    rows = [(plan["paths"][g], b, q["shift"][b], q["se"][b]) for g, q in zip(r["entangled"], r["heard"]["silent"]["pairs"]) for b in (0, 1)]
    y = np.arange(len(rows))
    left.axvline(0, color="#c9c8c3", lw=1)
    left.errorbar([100 * x[2] for x in rows], y, xerr=[196 * x[3] for x in rows], fmt="o", color=BLUE, ms=5, lw=1.5)
    left.set_yticks(y[::2] + 0.5, [f"{p[-1]} слушает {p[0]}" for p, *_ in rows[::2]])
    left.invert_yaxis()
    left.set_xlabel("сдвиг у второй частицы, %")
    left.set_title(f"Слышит ли вторая частица первую: p = {r['heard']['silent']['p']:.2f}\n(по две настройки на пару, интервалы 95 %)", fontsize=11, loc="left")
    for name, centres, color, label, mark in (("schumann", rhythm.SCHUMANN, BLUE, "частоты Шумана", "o"), ("comparison", rhythm.COMPARISON, GREY, "посторонние частоты", "s")):
        q = r["rhythm"][f"silent {name}"]
        right.plot(centres, np.max([q["score"][k] for k in rhythm.KINDS], axis=0), mark, color=color, ms=8, label=f"{label}: p = {q['p']:.2f}")
    right.axhline(0, color="#c9c8c3", lw=1)
    right.set_ylim(-2, 6)
    right.set_xlabel("частота, Гц")
    right.set_ylabel("отклонение от случайного, сигм")
    right.set_title("Ритм второй частицы, зависящий от действий с первой", fontsize=11, loc="left")
    right.legend(frameon=False, loc="upper right")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main(name: str) -> None:
    folder, plan = program.load(name)
    out = Path("reports/QHKC_ibm") / name
    if out.exists():
        raise SystemExit("Отчёт уже есть и не перезаписывается.")
    r = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True)
    order = json.loads((folder / "order_result.json").read_text(encoding="utf-8")) if (folder / "order_result.json").exists() else None
    jobs = [{k: v for k, v in x.items() if k != "id"} for x in json.loads((folder / "jobs.json").read_text())]
    (out / "result.json").write_text(json.dumps({"device": plan["device"], "paths": plan["paths"], "shots": plan["shots"], "rep_delay": plan["rep_delay"], "plan_sha256": plan["sha256"],
                                                 "jobs": jobs, "order_test": order, "result": r}, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    (out / "report.txt").write_text((folder / "result.txt").read_text(encoding="utf-8") + f"\n\nSHA-256 плана: {plan['sha256']}\n", encoding="utf-8", newline="\n")
    figure(plan, r, out / "result.png")


if __name__ == "__main__":
    main(sys.argv[1])
