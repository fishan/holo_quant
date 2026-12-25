"""How weak a stream of unknown signature can the tuner find, and does it stay silent when there is none?

    PYTHONPATH=src python -m holo_quant.qhkc_stream.study --config configs/qhkc_stream.json --out DIR

The tuner gets the record and the schedule of its first half; the schedule of the second half is used here only, to judge the scores.
"""
from __future__ import annotations

from ..qhkc_v3 import check_seed, common                                       # common first: limits BLAS threads

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import binomtest, mannwhitneyu, ttest_1samp

from . import ether, tuner

KINDS = (*ether.STREAMS, *ether.CONTROLS, *ether.QUANTUM)
ALPHA = 0.01


def judge(score, s) -> tuple[float, float]:
    """AUC on the sealed half and the one-sided chance of it; valid whatever the noise is, because the schedule was drawn at random."""
    return tuner.auc(score, s), float(mannwhitneyu(score[s > 0], score[s < 0], alternative="greater", method="asymptotic").pvalue)


def oracle(x, y, truth, test, length) -> np.ndarray:
    """Matched filter that knows waveform, phase and delay (after the same whitening)."""
    f = np.fft.rfft(x - x.mean(1, keepdims=True))
    gain = np.fft.rfft(y) / np.where(np.abs(f) < 1e-9, 1, f)
    u = np.fft.irfft(np.fft.rfft(truth["waveform"]) * gain, x.shape[1])
    return (tuner.part(y, test, length, truth["delay"])[0] * tuner.part(u, test, length, truth["delay"])[0]).sum((0, 2))


def one(args):
    kind, level, number, seed, c = args
    x, s, truth = ether.session([seed, KINDS.index(kind), round(level * 1e5), number], kind, level, c)
    n, y = len(s) // 2, tuner.flatten(x)
    opened, sealed = np.arange(n), np.arange(n, 2 * n)
    scores, found = tuner.read(y, s[:n], opened, sealed, c["block"], c, tuner.METHODS, seed=number)
    if "waveform" in truth:
        scores["oracle"] = oracle(x, y, truth, sealed, c["block"])
    out = {m: judge(v, s[n:]) for m, v in scores.items()}
    if kind in ether.CONTROLS:                                                 # what the same search "finds" where it was tuned
        same = tuner.read(y, s[:n], opened, opened, c["block"], c, tuner.SEARCHES)[0]
        out["open_half"] = (tuner.auc(same[found["auto"]], s[:n]), 1.0)
    return kind, level, out, found["auto"]


def detuned(args):
    """Reading a steady tone at a frequency that is wrong by k / (length of the open half)."""
    number, seed, c, level, steps = args
    rng = np.random.default_rng([seed, 99, number])
    n, length = c["blocks"] // 2, c["block"]
    x, s, _ = ether.session([seed, 98, number], "silence", 0.0, c)
    f, t = rng.uniform(0.05, 0.4), np.arange(x.shape[1])
    x = x + level * math.sqrt(2) * np.cos(2 * np.pi * f * t + rng.uniform(0, 6.28, (len(x), 1))) * ether.switched(s, length, 0, len(t))
    y, opened = tuner.flatten(x), np.arange(n)
    return [tuner.auc(tuner.read_tone(y, s[:n], opened, opened + n, length, 0, f + k / (n * length)), s[n:]) for k in steps]


def threshold(levels, rates, goal=0.8) -> float:
    """Level at which the detection rate reaches ``goal`` (log interpolation, first crossing)."""
    if rates[0] >= goal:
        return levels[0]
    for a, b, p, q in zip(levels, levels[1:], rates, rates[1:]):
        if q >= goal:
            return math.exp(math.log(a) + (goal - p) / (q - p) * math.log(b / a))
    return math.inf


def run(cfg: dict):
    c, seed = {**cfg["ether"], **cfg["tuner"]}, check_seed(cfg["seed"])
    jobs = [(k, a, i, seed, c) for k in ether.STREAMS for a in cfg["levels"] for i in range(cfg["sessions"])]
    jobs += [(k, 0.0, i, seed, c) for k in (*ether.CONTROLS, "entangled") for i in range(cfg["control_sessions"])]
    jobs += [("coupled", 0.0, i, seed, c) for i in range(cfg["sessions"])]
    raw: dict = {}
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        for kind, level, out, chosen in ex.map(one, jobs, chunksize=4):
            raw.setdefault((kind, level), []).append((out, chosen))
        steps = cfg["detuning"]["steps"]
        curve = np.array(list(ex.map(detuned, [(i, seed, c, cfg["detuning"]["level"], steps) for i in range(cfg["sessions"])])))
    table = {}
    for (kind, level), v in raw.items():
        table[f"{kind}/{level}"] = {"sessions": len(v), "chosen": {m: sum(q == m for _, q in v) for m in tuner.SEARCHES},
                                    "methods": {m: {"auc": float(np.mean([o[m][0] for o, _ in v])), "found": int(sum(o[m][1] < ALPHA for o, _ in v))} for m in v[0][0]}}
    rate = lambda k, a, m="auto": table[f"{k}/{a}"]["methods"][m]["found"] / table[f"{k}/{a}"]["sessions"]        # noqa: E731
    levels, p = cfg["levels"], cfg["points"]
    limits = {k: {m: threshold(levels, [rate(k, a, m) for a in levels]) for m in (*tuner.METHODS, *(("oracle",) if k != "link" else ()))} for k in ether.STREAMS}
    better = lambda a, b, kinds: float(ttest_1samp([o[a][0] - o[b][0] for k in kinds for v in levels for o, _ in raw[k, v]], 0, alternative="greater").pvalue)   # noqa: E731
    gain = lambda a, b, kinds: float(np.mean([o[a][0] - o[b][0] for k in kinds for v in levels for o, _ in raw[k, v]]))       # noqa: E731
    law = [ether.laws(c["coupling"]), ether.laws(0.0)]
    difference = {"entangled": float(np.abs(law[1][1] - law[1][0]).max()), "coupled": float(np.abs(law[0][1] - law[0][0]).max())}
    false = {k: float(binomtest(table[f"{k}/0.0"]["methods"]["auto"]["found"], cfg["control_sessions"], ALPHA, alternative="greater").pvalue) for k in (*ether.CONTROLS, "entangled")}
    detuning = dict(zip(map(str, steps), curve.mean(0).tolist()))
    opened = {k: table[f"{k}/0.0"]["methods"]["open_half"]["auc"] for k in ether.CONTROLS}
    comparison = {"vectron - bands": [gain("vectron", "bands", ("drift", "link")), better("vectron", "bands", ("drift", "link"))],
                  "vectron - logistic": [gain("vectron", "logistic", ("drift", "link")), better("vectron", "logistic", ("drift", "link"))],
                  "code_holo - code": [gain("code_holo", "code", ("code",)), better("code_holo", "code", ("code",))]}
    verdict = {
        "S1": min(false.values()) > 0.01,
        "S2": difference["entangled"] < 1e-12 and difference["coupled"] > 1e-3 and rate("coupled", 0.0) >= 0.9,
        "S3": all(rate(k, a) >= 0.8 for k, a in p.items()),
        "S4": all(rate(k, a, "untuned") <= 0.2 for k, a in p.items()),
        "S5": all(limits[k]["auto"] <= 4 * limits[k]["oracle"] for k in ("tone", "code")),
        "S6": detuning["0"] >= 0.95 and all(v <= 0.6 for k, v in detuning.items() if abs(int(k)) >= 2),
        "S7": min(opened.values()) >= 0.7,
        "S8": comparison["vectron - bands"][1] > 0.01 and comparison["code_holo - code"][1] > 0.01}
    finite = {k: {m: v if math.isfinite(v) else None for m, v in d.items()} for k, d in limits.items()}
    return {"table": table, "thresholds": finite, "law_difference": difference, "false_alarm_p": false, "detuning": detuning, "open_half": opened,
            "comparison": comparison, "verdict": {k: bool(v) for k, v in verdict.items()}}, {}


NAMES = {"untuned": "без настройки", "tone": "поиск частоты", "code": "поиск кода", "code_holo": "код, только фаза (HoloEngine)", "bands": "поиск полос",
         "logistic": "логистическая", "vectron": "AxisMix (Vectron)", "auto": "ТЮНЕР", "oracle": "знает подпись"}
STREAM = {"tone": "ровный тон", "drift": "плывущий тон", "code": "повторяющийся код", "link": "связь датчиков", "silence": "тишина", "foreign": "только чужие",
          "entangled": "запутанность без связи", "coupled": "слабая физическая связь"}


def figures(res, arrays, out) -> None:
    import matplotlib.pyplot as plt

    fig, axes = common.axes(5, 3.7, 3.9)
    levels = res["config"]["levels"]
    english = {"tone": "steady tone", "drift": "wandering tone", "code": "repeating code", "link": "shared band noise"}
    for ax, kind in zip(axes, ether.STREAMS):
        for m, name, col in (("oracle", "knows the signature", 4), ("auto", "tuner", 0), ("untuned", "not tuned", 1)):
            y = [res["table"][f"{kind}/{a}"]["methods"].get(m, {}).get("found") for a in levels]
            if y[0] is not None:
                ax.plot(levels, np.array(y) / res["config"]["sessions"], common.MARKERS[col] + "-", color=common.COLORS[col], lw=2, ms=6, label=name)
        ax.set(xscale="log", ylim=(-0.03, 1.03), title=english[kind], xlabel="stream / noise amplitude")
        ax.set_xticks(levels, [f"{a:g}" for a in levels], fontsize=8)
        ax.minorticks_off()
    axes[0].set_ylabel("sessions with a find")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="outside lower center", ncols=3)
    k = list(res["detuning"])
    axes[4].plot(range(len(k)), list(res["detuning"].values()), "o-", color=common.COLORS[0], lw=2, ms=6)
    axes[4].axhline(0.5, color="#999999", ls="--", lw=1)
    axes[4].set(title="frequency error (tone)", xlabel="error, 1 / length of the open half", ylabel="AUC on the sealed half", ylim=(0.45, 1.03))
    axes[4].set_xticks(range(len(k)), k)
    fig.savefig(out / "tuner.png", dpi=130)
    plt.close(fig)


def report(res: dict) -> str:
    cfg, T = res["config"], res["table"]
    methods = [m for m in NAMES if m != "oracle"] + ["oracle"]
    L = ["# Тюнер на симуляторе эфира (таблицы прогона)", "", f"Коммит `{res['commit']}`, {res['seconds']:.0f} с. Поток в эфир заложен нами: это проверка приёмника, а не поиск явления.", "",
         "## Предсказания", ""] + common.verdict_table(cfg["predictions"], res["verdict"])
    L += ["", f"## Доля сеансов, где поток найден на запечатанной половине (p < {ALPHA})", "", "| Поток | сила | " + " | ".join(NAMES[m] for m in methods) + " |", "|" + "---|" * (len(methods) + 2)]
    for key, r in T.items():
        kind, level = key.split("/")
        cells = [f"{r['methods'][m]['found'] / r['sessions']:.2f}" if m in r["methods"] else "—" for m in methods]
        L.append(f"| {STREAM[kind]} | {level if kind in ether.STREAMS else '—'} | " + " | ".join(cells) + " |")
    L += ["", f"Сеансов на строку: {cfg['sessions']}, в контролях {cfg['control_sessions']}. Сила — отношение амплитуды потока к шуму.", "", "## Средний AUC", "",
          "| Поток | сила | " + " | ".join(NAMES[m] for m in methods) + " |", "|" + "---|" * (len(methods) + 2)]
    for key, r in T.items():
        kind, level = key.split("/")
        L.append(f"| {STREAM[kind]} | {level if kind in ether.STREAMS else '—'} | " + " | ".join(f"{r['methods'][m]['auc']:.3f}" if m in r["methods"] else "—" for m in methods) + " |")
    L += ["", "## Самый слабый поток, который находят в 80 % сеансов", "", "| Поток | " + " | ".join(NAMES[m] for m in methods) + " |", "|" + "---|" * (len(methods) + 1)]
    show = lambda k, m: "—" if m not in res["thresholds"][k] else f"> {cfg['levels'][-1]}" if res["thresholds"][k][m] is None else f"{res['thresholds'][k][m]:.3f}"   # noqa: E731
    L += [f"| {STREAM[k]} | " + " | ".join(show(k, m) for m in methods) + " |" for k in ether.STREAMS]
    L += ["", "## Контроли", "", "| Контроль | ложных находок тюнера | p против 1 % | AUC на открытой половине | AUC на запечатанной |", "|---|---|---|---|---|"]
    for k, v in res["false_alarm_p"].items():
        r = T[f"{k}/0.0"]
        L.append(f"| {STREAM[k]} | {r['methods']['auto']['found']} из {r['sessions']} | {v:.3f} | {res['open_half'].get(k, float('nan')):.3f} | {r['methods']['auto']['auc']:.3f} |")
    L += ["", f"Наибольшая разница законов Боба при двух действиях Алисы: запутанность без связи {res['law_difference']['entangled']:.1e}, со связью {res['law_difference']['coupled']:.3f}.",
          "", "## Ошибка настройки частоты", "", "| Ошибка, 1/длина открытой половины | " + " | ".join(res["detuning"]) + " |", "|" + "---|" * (len(res["detuning"]) + 1),
          "| AUC | " + " | ".join(f"{v:.3f}" for v in res["detuning"].values()) + " |", "", "## Сравнение методов (средняя разность AUC, p одностороннее)", "", "| | разность | p |", "|---|---|---|"]
    L += [f"| {k} | {a:+.4f} | {b:.3g} |" for k, (a, b) in res["comparison"].items()]
    return "\n".join(L + ["", "![tuner](tuner.png)", ""])


if __name__ == "__main__":
    common.study_main(__doc__, run, report, figures)
