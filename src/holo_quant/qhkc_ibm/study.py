"""Does a qubit hear what is done to another one, and does entanglement add anything?

    PYTHONPATH=src python -m holo_quant.qhkc_ibm.study --config configs/qhkc_ibm.json --out DIR

A LINK is (listener, speaker): the change of the listener's outcome when the speaker's setting changes, for either setting of the listener.
The settings were shuffled inside every job and every pair, so comparing circuits inside a job is immune to drift; the standard errors come from the
scatter between circuits, not from counting shots. Sham speakers (settings of another job) show what the method gives when nothing can be heard.

    partner, test a   listener and speaker are entangled            partner, test b   the same qubits and pulses, never entangled
    partner, test c   never entangled, farther apart                stranger          qubits of different pairs in the same run (test a)

Reading errors that depend on the other qubit's OUTCOME turn a change of the correlation E into an apparent signal eps * dE. That needs entanglement
but no influence of the setting; it is fitted (one eps per link) and removed before anything is called unexplained.
"""
from __future__ import annotations

from ..qhkc_v3 import common                                                           # first: limits BLAS threads

import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2

from . import records


def contrast(x: np.ndarray, own: np.ndarray, speaker: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shift of the listener's fraction of zeros, speaker's setting 0 minus 1, and its variance, for own = 0, 1. Arrays are [job, circuit]."""
    shift, var = np.zeros(2), np.zeros(2)
    for u in (0, 1):
        m = own == u
        n = m.sum(1, keepdims=True)
        s = np.where(m, (speaker == 0) - np.where(m, speaker == 0, 0).sum(1, keepdims=True) / n, 0.0)
        y = np.where(m, x - np.where(m, x, 0).sum(1, keepdims=True) / n, 0.0)
        total = (s ** 2).sum()
        shift[u] = (s * y).sum() / total
        var[u] = (s ** 2 * (y - shift[u] * s) ** 2).sum() / total ** 2 * m.sum() / (m.sum() - len(x) - 1)
    return shift, var


def heard(x, own, speaker) -> float:
    """AUC with which the speaker's setting is read from single circuits of the second half of the jobs; signs learned on the first half."""
    from ..qhkc_v3.stage_e_data import auc

    half = len(x) // 2
    shift, var = contrast(x[:half], own[:half], speaker[:half])
    y = np.zeros(x[half:].shape)
    for u in (0, 1):
        m = own[half:] == u
        y += np.where(m, x[half:] - (np.where(m, x[half:], 0).sum(1) / m.sum(1))[:, None], 0) * shift[u] / var[u]
    s = speaker[half:]
    return auc(y[s == 0], y[s == 1])


def links(r: records.Records, pairs, f: dict, near: dict, kind: str) -> list[dict]:
    out, n = [], len(pairs)
    for g in range(n):
        for side in (0, 1):
            x, own, me = r.zeros[:, :, g, side], r.setting[:, :, g, side], pairs[g][side]
            for h in range(n):
                for other in (0, 1):
                    if h == g and other == side or pairs[h][other] == me or (kind != "a" and h != g):
                        continue
                    speaker, you = r.setting[:, :, h, other], pairs[h][other]
                    shift, var = contrast(x, own, speaker)
                    sham = contrast(x, own, np.roll(speaker, 1, axis=0))
                    row = {"listener": me, "speaker": you, "role": "partner" if h == g else "stranger", "detuning": f[me] - f[you] if me in f and you in f else None, "distance": records.distance(near, me, you),
                           "shift": shift.tolist(), "var": var.tolist(), "p": float(chi2.sf((shift ** 2 / var).sum(), 2)), "p_sham": float(chi2.sf((sham[0] ** 2 / sham[1]).sum(), 2)),
                           "power": float((shift ** 2 - var).mean())}
                    if h == g:
                        de = contrast(r.corr[:, :, g], own, speaker)[0]
                        eps = (shift * de / var).sum() / (de ** 2 / var).sum()
                        row |= {"dE": de.tolist(), "eps": float(eps), "p_rest": float(chi2.sf(((shift - eps * de) ** 2 / var).sum(), 1)), "auc": heard(x, own, speaker)}
                    out.append(row)
    return out


def rms(rows) -> float:
    """Root mean square shift with the noise subtracted."""
    return math.sqrt(max(0.0, float(np.mean([r["power"] for r in rows])))) if rows else float("nan")


def excess(a, b, rng, draws: int) -> tuple[float, float]:
    """Mean difference of squared shifts between matched links and its one-sided sign-flip p."""
    d = np.array([x["power"] - y["power"] for x, y in zip(a, b)])
    flips = rng.choice((-1, 1), size=(draws, len(d))) @ d / len(d)
    return float(d.mean()), float((1 + (flips >= d.mean()).sum()) / (1 + draws))


def run(cfg: dict):
    root, alpha, near_mhz, far_mhz = Path(cfg["data"]), cfg["alpha"], cfg["near_mhz"], cfg["far_mhz"]
    rng = np.random.default_rng(cfg["seed"])
    table, wrong = {}, 0
    for (device, test), (rec, archive, summary, pairs) in records.SETS.items():
        r = records.read(root, rec, archive)
        wrong += int((records.differences(r.counts) != np.array(records.published(root, rec, summary))).sum())
        table[f"{device}/{test}"] = links(r, pairs, *records.chip(root, rec, device), test)
    for device, (archive, _) in records.NEWER.items():
        r = records.read(root, records.NEW, archive, bits=(2, 5))
        table[f"{device}/a"] = links(r, cfg["pairs_2025"][device], *records.chip(root, records.NEW, device[:-2]), "a")
    old = [k for k in table if "25/" not in k]
    pick = lambda tests, role, sets=old, low=0.0, high=math.inf: [r for k in sets if k[-1] in tests for r in table[k] if r["role"] == role and (low == 0 and high == math.inf or low <= abs(r["detuning"]) < high)]   # noqa: E731
    everything = [r for k in table for r in table[k]]
    sham = [r["p_sham"] for r in everything]
    hits = lambda rows, key="p": [r for r in rows if r[key] < alpha / max(len(rows), 1)]                                          # noqa: E731
    curve = {}
    for name, tests, role in (("partner, entangled", "a", "partner"), ("partner, not entangled", "b", "partner"), ("stranger", "a", "stranger")):
        curve[name] = [{"from": lo, "to": hi, "links": len(q := pick(tests, role, old, lo, hi)), "rms": rms(q), "hits": len(hits(q))} for lo, hi in zip(cfg["bins"], cfg["bins"][1:])]
    # the same links with and without entanglement, far from resonance
    both = [(x, y) for d in ("kyoto", "brisbane", "sherbrooke", "kyiv") for x in table[f"{d}/a"] if x["role"] == "partner" and abs(x["detuning"]) >= far_mhz
            for y in table[f"{d}/b"] if (y["listener"], y["speaker"]) == (x["listener"], x["speaker"])]
    fa, fb = [x for x, _ in both], [y for _, y in both]
    raw = excess(fa, fb, rng, cfg["draws"])
    rest = hits(fa, "p_rest")
    kingston = pick("a", "partner", ["kingston25/a"])
    groups = {f"{k}": {"links": len(q := pick(k[-1], "partner", [k])), "hits": len(hits(q)), "rms": rms(q), "largest": max(max(map(abs, r["shift"])) for r in q),
                       "best_auc": max(r["auc"] for r in q)} for k in table}
    strangers = pick("a", "stranger")
    b_near, b_far = rms(pick("b", "partner", old, 0, near_mhz)), rms(pick("b", "partner", old, far_mhz))
    a_far, sham_p = rms(fa), float(binomtest(sum(p < alpha for p in sham), len(sham), alpha, alternative="greater").pvalue)
    verdict = {
        "I1": wrong == 0,
        "I2": sham_p > 0.01 and min(sham) > alpha / len(sham),
        "I3": all(groups[f"{d}/b"]["hits"] > 0 for d in ("kyoto", "brisbane", "sherbrooke", "kyiv")),
        "I4": b_near >= 5 * b_far,
        "I5": len(hits(strangers)) > 0,
        "I6": raw[1] < 0.01,
        "I7": len(rest) == 0,
        "I8": len(hits(kingston)) == 0}
    return {"groups": groups, "curve": curve, "sham": {"links": len(sham), "below_alpha": sum(p < alpha for p in sham), "p": sham_p, "smallest": min(sham)},
            "resonance": {"near": b_near, "far": b_far}, "far_links": {"links": len(both), "rms_entangled": a_far, "rms_not_entangled": rms(fb), "excess": raw, "hits_entangled": len(hits(fa)),
                                                                       "hits_not_entangled": len(hits(fb)), "unexplained": rest},
            "strangers": {"links": len(strangers), "hits": sorted(hits(strangers), key=lambda r: r["p"])}, "table": {k: [r for r in v if r["role"] == "partner"] for k, v in table.items()},
            "verdict": {k: bool(v) for k, v in verdict.items()}}, {}


def figures(res, arrays, out) -> None:
    import matplotlib.pyplot as plt

    fig, axes = common.axes(2, 6.0, 4.4)
    for ax, test, title in ((axes[0], "b", "never entangled"), (axes[1], "a", "entangled")):
        for k, (device, col) in enumerate(zip(("kyoto", "brisbane", "sherbrooke", "kyiv"), (0, 1, 2, 3))):
            rows = res["table"][f"{device}/{test}"]
            y = [100 * math.sqrt(max(r["power"], 0)) for r in rows]
            ax.plot([max(abs(r["detuning"]), 0.3) for r in rows], np.maximum(y, 0.004), common.MARKERS[col], color=common.COLORS[col], ms=6, label="ibm_" + device)
        ax.axhline(0.013, color="#999999", ls="--", lw=1)
        ax.set(xscale="log", yscale="log", ylim=(0.003, 5), xlabel="frequency difference of the two qubits, MHz", title=title)
    axes[0].set_ylabel("shift heard by the listener, % (noise removed)")
    axes[0].text(0.32, 0.0145, "typical noise of one link", color="#666666", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="outside lower center", ncols=4)
    fig.savefig(out / "resonance.png", dpi=140)
    plt.close(fig)


def report(res: dict) -> str:
    cfg, F = res["config"], res["far_links"]
    pc = lambda v: "—" if v is None or not math.isfinite(v) else f"{100 * v:.3f} %"                                               # noqa: E731
    L = ["# Слышит ли кубит, что делают с другим: пересчёт открытых данных IBM (таблицы прогона)", "", f"Коммит `{res['commit']}`, {res['seconds']:.0f} с.", "", "## Предсказания", ""]
    L += common.verdict_table(cfg["predictions"], res["verdict"])
    L += ["", "## Пары по сериям", "", "Тест a — пара запутана, b — те же кубиты без запутанности, c — без запутанности и дальше друг от друга; 25 — данные 2025 года (запутаны).", "",
          "| Серия | связей (слушатель, говорящий) | сдвиг достоверен | средний сдвиг (СКЗ без шума) | наибольший | расписание читается по одному запуску, лучший AUC |", "|---|---|---|---|---|---|"]
    L += [f"| {k} | {g['links']} | {g['hits']} | {pc(g['rms'])} | {pc(g['largest'])} | {g['best_auc']:.3f} |" for k, g in res["groups"].items()]
    L += ["", f"Достоверность: p < {cfg['alpha']} с поправкой Бонферрони внутри серии.", "", "## Разность частот решает", "", "| Разность частот, МГц | " + " | ".join(res["curve"]) + " |", "|---|---|---|---|"]
    for row in zip(*res["curve"].values()):
        L.append(f"| {row[0]['from']:g}–{row[0]['to']:g} | " + " | ".join(f"{pc(c['rms'])} ({c['hits']} из {c['links']})" for c in row) + " |")
    L += ["", "В скобках — достоверных связей. stranger — кубиты разных пар, никогда не запутанные между собой, в тех же запусках.",
          "", f"## Вдали от резонанса (от {cfg['far_mhz']} МГц), одни и те же пары", "", "| | запутаны | не запутаны |", "|---|---|---|",
          f"| средний сдвиг | {pc(F['rms_entangled'])} | {pc(F['rms_not_entangled'])} |", f"| достоверных связей из {F['links']} | {F['hits_entangled']} | {F['hits_not_entangled']} |", "",
          f"Превышение с запутанностью: p = {F['excess'][1]:.2g}.", "", "Связи, где после вычета ошибки чтения, зависящей от исхода партнёра, что-то осталось:", ""]
    if F["unexplained"]:
        L += ["| Слушатель ← говорящий | разность частот, МГц | сдвиги, 10⁻⁴ | изменение корреляции | p остатка |", "|---|---|---|---|---|"]
        L += [f"| {r['listener']} ← {r['speaker']} | {r['detuning']:.0f} | {', '.join(f'{1e4 * s:+.1f} ± {1e4 * math.sqrt(v):.1f}' for s, v in zip(r['shift'], r['var']))} | {', '.join(f'{e:+.2f}' for e in r['dE'])} | {r['p_rest']:.1e} |" for r in F["unexplained"]]
    else:
        L.append("Нет.")
    L += ["", f"## Чужие кубиты: {len(res['strangers']['hits'])} достоверных связей из {res['strangers']['links']}", "", "| Слушатель ← говорящий | расстояние по чипу | разность частот, МГц | сдвиги, 10⁻⁴ | p |", "|---|---|---|---|---|"]
    L += [f"| {r['listener']} ← {r['speaker']} | {r['distance']} | {r['detuning']:.1f} | {', '.join(f'{1e4 * s:+.1f}' for s in r['shift'])} | {r['p']:.1e} |" for r in res["strangers"]["hits"][:25]]
    s = res["sham"]
    L += ["", f"## Контроль метода\n\nПодставные говорящие (расписание другого запуска): p < {cfg['alpha']} в {s['below_alpha']} из {s['links']} связей, ожидается {cfg['alpha'] * s['links']:.0f}; наименьшее p = {s['smallest']:.1e}."]
    return "\n".join(L + ["", "![resonance](resonance.png)", ""])


if __name__ == "__main__":
    common.study_main(__doc__, run, report, figures)
