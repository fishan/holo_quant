"""Series of rhythm experiments: the other Schumann frequencies, A transformed at each of them, and one foreign frequency. Uses keyed.py for every frequency.

    python -m holo_quant.qhkc_ibm.series plan NAME --device D     simulate NAME [--at HERTZ --size S]     trial NAME     submit NAME     fetch NAME     analyse NAME

All frequencies use the same pairs and the same circuit. The jobs go round the frequencies, first jobs of all, then second jobs of all, so slow changes of the device hit them equally.

Rules, fixed before any run: every frequency is judged by keyed.py; for the four Schumann frequencies p is multiplied by 4, the threshold is 0.01. The result is computed once, when all
jobs of all frequencies are finished. The foreign frequency tells whether a signal, if there is one, belongs to the Schumann frequencies or to any rhythm.
"""
from __future__ import annotations

import argparse
import json
import sys
from types import SimpleNamespace

import numpy as np

from . import __main__ as program, keyed

SCHUMANN, FOREIGN = (14.3, 20.8, 27.3, 33.8), (24.05,)
REPEATS = 50


def names(name: str) -> dict:
    """{frequency: name of its plan}"""
    return {f: f"{name}_{f:g}" for f in SCHUMANN + FOREIGN}


def summary(results: dict) -> tuple[str, dict]:
    """results {frequency: result of keyed.analyse} -> verdict and corrected p-values."""
    p = {f: min(1.0, r["silent"]["p"] * (len(SCHUMANN) if f in SCHUMANN else 1)) if "silent" in r else None for f, r in results.items()}
    unusable = [f for f in results if p[f] is None or results[f]["verdict"] == "check failed"]
    heard = [f for f in results if f not in unusable and p[f] < keyed.ALPHA]
    real = [f for f in heard if results[f]["verdict"] in ("unexplained", "undecided")]
    if real and all(results[f]["verdict"] == "undecided" for f in real):
        verdict = "undecided"
    elif any(f in SCHUMANN for f in real):
        verdict = "any rhythm" if any(f in FOREIGN for f in real) else "schumann"
    elif real:
        verdict = "foreign only"
    elif heard:
        verdict = "chip"
    else:
        verdict = "incomplete" if unusable else "nothing"
    return verdict, p


TEXT = {"nothing": "Ни на одной частоте вторая частица ритма первой НЕ слышит.",
        "incomplete": "На пригодных частотах сигнала нет, но часть данных для вывода не годится.",
        "undecided": "Ритм слышен слабо. Контроль без запутанности сигнал такого размера мог пропустить. Вывода нет, нужно больше запусков.",
        "chip": "Ритм слышен, но это связь внутри чипа или его собственный гул, а не канал через запутанность.",
        "any rhythm": "Ритм слышен и на посторонней частоте. Частоты Шумана не выделены. Необъяснённый сигнал, ЕЩЁ НЕ открытие: повторить на других кубитах и другой машине.",
        "foreign only": "Ритм слышен только на посторонней частоте. Необъяснённый сигнал, ЕЩЁ НЕ открытие: повторить на других кубитах и другой машине.",
        "schumann": "Ритм слышен на частоте Шумана и не слышен на посторонней. Необъяснённый сигнал, ЕЩЁ НЕ открытие: повторить на других кубитах и другой машине."}


ROW = {"nothing heard": "не слышит", "crosstalk": "связь внутри чипа", "hum": "гул чипа или окружения", "undecided": "сигнал, контроль слишком слаб", "unexplained": "необъяснённый сигнал",
       "check failed": "проверка расчёта не прошла", "no rhythm": "неверный порядок запусков", "no entangled pair": "нет запутанности"}


def report(results: dict) -> str:
    verdict, p = summary(results)
    L = [TEXT[verdict], "", f"  {'частота':<25}{'запутано пар':<15}{'p с поправкой':<16}{'разница не больше':<20}{'без связи p':<14}вывод"]
    for f, r in results.items():
        name = f"{r.get('hertz', f):.2f} Гц" + (" (посторонняя)" if f in FOREIGN else "")
        if "silent" in r:
            row = ROW["nothing heard" if p[f] >= keyed.ALPHA and r["verdict"] != "check failed" else r["verdict"]]
            limit = f"{100 * r['silent']['limit']:.3f} %"
            L.append(f"  {name:<25}{len(r['entangled']):<15}{p[f]:<16.3g}{limit:<20}{r['product']['p']:<14.3g}{row}")
        else:
            L.append(f"  {name:<25}{len(r['entangled']):<15}{ROW[r['verdict']]}")
    return "\n".join(L)


def cmd_plan(a) -> None:
    backend, paths, guard = keyed.choose(a.device, a.pairs)
    print(f"{len(paths)} пар: " + ", ".join(f"{p[0]}–{p[-1]}" for p in paths) + f"; сторожевые кубиты {guard}")
    plans = [keyed.new_plan(n, backend, a.device, paths, guard, a.jobs, a.seconds / len(names(a.name)) - a.jobs * keyed.OVERHEAD, f, a.repeats, None if a.seed is None else a.seed + k)
             for k, (f, n) in enumerate(names(a.name).items())]
    for plan in plans:
        keyed.store(plan)
    print(f"Всего {sum(p['jobs'] * keyed.need(p, p['rounds']) for p in plans):.0f} с и проба {keyed.need(plans[0], keyed.trial_rounds(plans[0])):.0f} с.")


def cmd_simulate(a) -> None:
    results, rng, prob = {}, np.random.default_rng(a.seed), None
    for f, n in names(a.name).items():
        _, plan, _ = keyed.files(n)
        if prob is None:                                                                      # the same circuit for all
            prob = keyed.cells_of(plan, program.fake_device(plan["device"]) if plan["device"].startswith("fake_") else None)
        test, jobs = a.test if a.at is not None and abs(f - a.at) < 1e-6 or a.all else "none", list(range(plan["jobs"]))
        results[f] = keyed.analyse(plan, [keyed.draw(plan, prob, j, rng, test, a.size) for j in jobs], jobs)
    what = "без искусственного эффекта" if a.at is None and not a.all else f"эффект {a.test} {100 * a.size:g} % на " + ("всех частотах" if a.all else f"{a.at:g} Гц")
    print(f"СИМУЛЯТОР, {what}. Это проверка программы, не результат опыта.\n\n" + report(results))


def cmd_trial(a) -> None:
    keyed.send(list(names(a.name).values())[0], True)


def cmd_submit(a) -> None:
    items = [keyed.files(n) for n in names(a.name).values()]
    trial = items[0][2].get("trial", {})
    if not trial.get("ok"):
        raise SystemExit("Сначала проба: команды trial и fetch. Она проверяет порядок запусков.")
    todo = [(k, str(j)) for j in range(items[0][1]["jobs"]) for k in range(len(items)) if str(j) not in items[k][2]]
    if not todo:
        raise SystemExit("Уже отправлено.")
    s = keyed.allowed(sum(keyed.need(items[k][1], items[k][1]["rounds"]) for k, _ in todo), len(todo), items[0][1]["device"])
    backend = s.backend(items[0][1]["device"])
    for k, j in todo:
        folder, plan, sent = items[k]
        sent.setdefault("trial", trial)                                                       # same circuit, one trial for all
        keyed.deliver(folder, plan, sent, j, backend)


def cmd_fetch(a) -> None:
    for n in names(a.name).values():
        if (program.ROOT / n / "jobs.json").exists():
            print(n)
            keyed.cmd_fetch(SimpleNamespace(name=n))


def cmd_analyse(a) -> None:
    if not all(keyed.ready(n) for n in names(a.name).values()):
        raise SystemExit("Итог считается один раз, когда готовы все задания на всех частотах.")
    results = {f: keyed.evaluate(n)[1] for f, n in names(a.name).items()}
    text = report(results)
    verdict, p = summary(results)
    (program.ROOT / f"{a.name}_series.json").write_text(json.dumps({"verdict": verdict, "p": p, "results": results}, indent=1), encoding="utf-8")
    (program.ROOT / f"{a.name}_series.txt").write_text(text, encoding="utf-8")
    print(text)


def main() -> None:
    p = argparse.ArgumentParser(prog="holo_quant.qhkc_ibm.series", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="command", required=True)
    q = s.add_parser("plan")
    q.add_argument("name")
    q.add_argument("--device", required=True)
    q.add_argument("--pairs", type=int, default=14)
    q.add_argument("--jobs", type=int, default=2, help="заданий на каждую частоту")
    q.add_argument("--seconds", type=float, default=560, help="время процессора на все частоты без пробы")
    q.add_argument("--repeats", type=int, default=REPEATS)
    q.add_argument("--seed", type=int)
    q.set_defaults(run=cmd_plan)
    q = s.add_parser("simulate")
    q.add_argument("name")
    q.add_argument("--at", type=float, help="частота искусственного эффекта")
    q.add_argument("--all", action="store_true", help="эффект на всех частотах")
    q.add_argument("--test", choices=("answer", "late", "crosstalk", "hum"), default="answer")
    q.add_argument("--size", type=float, default=0.001)
    q.add_argument("--seed", type=int, default=1)
    q.set_defaults(run=cmd_simulate)
    for name, f in (("trial", cmd_trial), ("submit", cmd_submit), ("fetch", cmd_fetch), ("analyse", cmd_analyse)):
        q = s.add_parser(name)
        q.add_argument("name")
        q.set_defaults(run=f)
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a.run(a)


if __name__ == "__main__":
    main()
