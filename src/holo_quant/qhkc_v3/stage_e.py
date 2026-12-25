"""Stage E of the v3 validation: the owner's AxisManifold layer as an analysis tool on exported simulator data.

    PYTHONPATH=src python -m holo_quant.qhkc_v3.stage_e --config configs/qhkc_sim_v3_stage_e.json --out DIR

Order of work: (1) stage_e_data computes laws with qhkc_sim, samples and writes three separate packages (public records; training /
validation labels; test labels with exact likelihood ratios); (2) stage_e_analysis turns the first two into scores of the test series;
(3) the scores are hashed; (4) only then the test package is opened here and the scores are judged against the exact ceiling.

AxisManifold is a trainable feed-forward layer without internal state. The results say nothing about a Vectron architecture with
resonance, adaptation and dynamic state.
"""
from __future__ import annotations

from . import check_seed, common                       # common first: limits BLAS threads

import hashlib
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata

from ..qhkc_sim.export import read_package
from . import stage_e_data as data

LINEAR, CLASSICAL = ("matched_filter", "holo_memory", "logistic"), ("matched_filter", "logistic", "logistic_products", "boosting")


# ====================================================================== judging
def placements(s: np.ndarray, y: np.ndarray):
    """AUC and DeLong's structural components."""
    a, b = s[y == 1], s[y == 0]
    m, n = len(a), len(b)
    r = rankdata(np.concatenate([a, b]))
    v1 = (r[:m] - rankdata(a)) / n
    v0 = 1 - (r[m:] - rankdata(b)) / m
    return float(v1.mean()), v1, v0


def compare(s1, s2, y) -> tuple[float, float, float]:
    """AUC(s1) - AUC(s2), its standard error (paired DeLong) and the two-sided p."""
    a1, u1, w1 = placements(s1, y)
    a2, u2, w2 = placements(s2, y)
    se = math.sqrt(np.var(u1 - u2, ddof=1) / len(u1) + np.var(w1 - w2, ddof=1) / len(w1))
    return a1 - a2, se, float(2 * norm.sf(abs(a1 - a2) / se)) if se > 0 else 1.0


def against_chance(s, y) -> tuple[float, float, float]:
    a, u, w = placements(s, y)
    se = math.sqrt(np.var(u, ddof=1) / len(u) + np.var(w, ddof=1) / len(w))
    return a, se, float(2 * norm.sf(abs(a - 0.5) / se)) if se > 0 else 1.0


def information(s, y, bins=20) -> float:
    """Mutual information (bits) of the binned score and the class, Miller-Madow corrected."""
    if np.ptp(s) == 0:
        return 0.0
    k = np.unique(np.searchsorted(np.quantile(s, np.linspace(0, 1, bins + 1)[1:-1]), s), return_inverse=True)[1]
    t = np.zeros((k.max() + 1, 2))
    np.add.at(t, (k, y), 1)
    p = t / t.sum()
    q = p.sum(1, keepdims=True) * p.sum(0, keepdims=True)
    return float((p[p > 0] * np.log2(p[p > 0] / q[p > 0])).sum() - (len(t) - 1) / (2 * len(s) * math.log(2)))


def holm(p: dict) -> dict:
    out, worst = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda t: t[1])):
        worst = max(worst, min(1.0, v * (len(p) - i)))
        out[k] = worst
    return out


# ====================================================================== study
def score(args):
    from . import stage_e_analysis as analysis             # imported in the worker: the judge does not need it

    root, name, method, n, seed, c = args
    if isinstance(method, tuple):
        return name, method[0], n, analysis.ablation(root / "public" / name, root / "labels" / name, method[0], method[1], n, seed, c), {"setting": method[1]}
    s, info = analysis.analyse(root / "public" / name, root / "labels" / name, method, n, seed, c)
    return name, method, n, np.asarray(s, dtype=float), info


def run(cfg: dict):
    from .stage_e_analysis import ABLATIONS, METHODS

    root = Path(cfg["export_dir"])
    if root.exists():
        raise SystemExit(f"{root} exists; exports are never overwritten")
    c, phys = cfg["analysis"], cfg["physics"]
    sizes, big, seed = phys["n_train"], phys["n_train"][-1], check_seed(cfg["seeds"]["analysis"])
    before = data.fingerprint(phys)
    info = data.export(phys, check_seed(cfg["seeds"]["data"]), root)
    cost = {m: i for i, m in enumerate(("logistic_products", "axis_network", "mlp", "boosting", "axis_layer"))}
    jobs = sorted(((root, t, m, n, seed, c) for t in info for m in METHODS for n in sizes), key=lambda j: (-j[3], cost.get(j[2], 9)))
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        done = {(t, m, n): (s, i) for t, m, n, s, i in ex.map(score, jobs)}
        extra = [(root, t, (a, done[t, "axis_network", big][1]["setting"]), big, seed, c) for t in cfg["ablation_tasks"] for a in ABLATIONS]
        done.update({(t, m, n): (s, i) for t, m, n, s, i in ex.map(score, extra)})
    digest = hashlib.sha256()
    for k in sorted(done):
        digest.update(repr(k).encode() + done[k][0].tobytes())
    after = data.fingerprint(phys)
    # -- only now the test labels and the likelihood ratios are read
    out, p_null, p_ceiling, p_chance = {}, {}, {}, {}
    truth = {t: read_package(root / "test" / t, groups=("truth",))["arrays"] for t in info}
    for t in info:
        y, llr = truth[t]["truth/test"].astype(int), truth[t]["truth/llr"]
        useless = np.abs(llr).max() < 1e-9
        post = 1 / (1 + np.exp(-llr))
        row = {**info[t], "ceiling": 0.5 if useless else data.auc(llr[y == 1], llr[y == 0]), "ceiling_information": 0.0 if useless else information(llr, y),
               "calibration_z": 0.0 if useless else float((post - y).mean() / math.sqrt((post * (1 - post)).mean() / len(y))), "methods": {}}
        for (tt, m, n), (s, i) in done.items():
            if tt != t:
                continue
            a, se, p = against_chance(s, y)
            r = {"auc": a, "se": se, "p_chance": p, "information": information(s, y), **{k: v for k, v in i.items() if k != "runs"}}
            if "runs" in i:
                r["single_runs"] = [data.auc(q[y == 1], q[y == 0]) for q in i["runs"]]
            if t == "null":
                p_null[m, n] = p
            else:
                d, _, q = compare(s, llr, y)
                p_ceiling[t, m, n] = q if d > 0 else 1.0
            p_chance[t, m, n] = p
            row["methods"][f"{m}/{n}"] = r
        out[t] = row
    label = lambda t: truth[t]["truth/test"].astype(int)                                  # noqa: E731
    diff = lambda t, a, b, n=big: compare(done[t, a, n][0], done[t, b, n][0], label(t))    # noqa: E731
    auc = lambda t, m, n=big: out[t]["methods"][f"{m}/{n}"]["auc"]                         # noqa: E731
    signal = [t for t in info if t != "null"]
    best = {(t, n): max(CLASSICAL, key=lambda m: auc(t, m, n)) for t in signal for n in sizes}
    versus_best = {f"{t}/{n}": (best[t, n], *diff(t, "axis_network", best[t, n], n)) for t in signal for n in sizes}
    top = {(t, n): max((*CLASSICAL, "mlp"), key=lambda m: auc(t, m, n)) for t in signal for n in sizes}
    versus_all = {f"{t}/{n}": (top[t, n], *diff(t, "axis_network", top[t, n], n)) for t in signal for n in sizes}
    versus_mlp = {f"{t}/{n}": diff(t, "axis_network", "mlp", n) for t in signal for n in sizes}
    parts = {f"{t}/{a}": diff(t, "axis_network", a) for t in cfg["ablation_tasks"] for a in ABLATIONS}
    hidden = ("memory", "pairs", "triples")
    h_null, h_ceiling = holm(p_null), holm(p_ceiling)
    h_lin, h_axis = holm({(t, m): p_chance[t, m, big] for t in hidden for m in LINEAR}), holm({t: p_chance[t, "axis_network", big] for t in hidden})
    h_best = holm({k: v[3] if v[1] > 0 else 1.0 for k, v in versus_all.items()})
    h_mlp = holm({t: versus_mlp[f"{t}/{big}"][2] for t in ("pairs", "triples")})
    weak = list(phys["weak"])
    verdict = {
        "V1": before == after and all(abs(r["calibration_z"]) < 4 for r in out.values()),
        "V2": min(h_null.values()) > 0.01,
        "V3": min(h_ceiling.values()) > 0.01,
        "V4": all(auc(t, "axis_network") >= max(auc(t, "matched_filter"), auc(t, "logistic")) - 0.02 for t in weak),
        "V5": min(h_lin.values()) > 0.01 and all(h_axis[t] < 0.01 and auc(t, "axis_network") > 0.5 for t in hidden),
        "V6": versus_mlp[f"pairs/{big}"][0] > 0 and versus_mlp[f"triples/{big}"][0] < 0 and max(h_mlp.values()) < 0.01,
        "V7": min(h_best.values()) > 0.01,
        "V8": max(abs(auc(t, "holo_memory", n) - auc(t, "matched_filter", n)) for t in info for n in sizes) <= 0.01}
    return {"tasks": out, "scores_sha256": digest.hexdigest(), "laws_sha256": [before, after], "versus_best_classical": versus_best, "versus_best_standard": versus_all, "versus_mlp": versus_mlp,
            "ablations": parts, "holm": {"null": min(h_null.values()), "ceiling": min(h_ceiling.values()), "linear": min(h_lin.values()),
                                         "axis": h_axis, "advantage": h_best, "mlp": h_mlp}, "verdict": {k: bool(v) for k, v in verdict.items()}}, {}


NAMES = {"matched_filter": "matched filter", "holo_memory": "holographic memory", "logistic": "logistic", "logistic_products": "logistic + products",
         "boosting": "boosting", "mlp": "MLP", "axis_layer": "one AxisManifold neuron", "axis_network": "AxisManifold network"}


def figures(res, arrays, out) -> None:
    import matplotlib.pyplot as plt

    big, small = res["config"]["physics"]["n_train"][-1], res["config"]["physics"]["n_train"][0]
    fig, axes = common.axes(2, 6.6, 4.8)
    shown = (("matched_filter", 0), ("logistic_products", 2), ("mlp", 5), ("axis_network", 1))
    names = list(res["tasks"])
    y = np.arange(len(names))[::-1]
    for ax, n in zip(axes, (small, big)):
        for m, col in shown:
            ax.plot([res["tasks"][t]["methods"][f"{m}/{n}"]["auc"] for t in names], y, common.MARKERS[col], color=common.COLORS[col], ms=8, label=NAMES[m])
        ax.plot([res["tasks"][t]["ceiling"] for t in names], y, "|", ms=20, mew=2.5, color="#222222", label="exact ceiling")
        ax.axvline(0.5, color="#999999", lw=1, ls="--")
        ax.set(yticks=y, yticklabels=names, xlabel="AUC on 10000 test series", title=f"{n} training series", xlim=(0.47, 0.93))
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="outside lower center", ncols=5)
    fig.savefig(out / "analysis.png", dpi=150)
    plt.close(fig)


def report(res: dict) -> str:
    cfg = res["config"]
    sizes, big = cfg["physics"]["n_train"], cfg["physics"]["n_train"][-1]
    L = ["# QHKC-sim v3, этап E: слой AxisManifold на экспортированных данных (таблицы прогона)", "", f"Коммит `{res['commit']}`, {res['seconds']:.0f} с.", "",
         "Слой — обучаемый и без внутреннего состояния; о динамической архитектуре Vectron результаты не говорят.", "", "## Предсказания", ""]
    L += common.verdict_table(cfg["predictions"], res["verdict"])
    for n in sizes:
        L += ["", f"## AUC на 10 000 проверочных серий, обучение на {n}", "", "| Задача | категория | потолок | " + " | ".join(NAMES.values()) + " |", "|" + "---|" * (len(NAMES) + 3)]
        for t, r in res["tasks"].items():
            L.append(f"| {t} | {r['category'] or '—'} | **{r['ceiling']:.3f}** | " + " | ".join(f"{r['methods'][f'{m}/{n}']['auc']:.3f}" for m in NAMES) + " |")
    L += ["", f"Стандартная ошибка AUC не больше {max(m['se'] for r in res['tasks'].values() for m in r['methods'].values()):.4f}.",
          "", f"## Информация о классе в оценке метода, бит на серию (обучение на {big})", "", "| Задача | потолок | " + " | ".join(NAMES.values()) + " |", "|" + "---|" * (len(NAMES) + 2)]
    L += [f"| {t} | {r['ceiling_information']:.3f} | " + " | ".join(f"{r['methods'][f'{m}/{big}']['information']:.3f}" for m in NAMES) + " |" for t, r in res["tasks"].items()]
    L += ["", "## Сеть AxisManifold против других (разность AUC ± ошибка, p без поправки)", "", "| Задача / обучение | лучший метод без нейросетей | разность | p | против MLP | p | лучший из всех стандартных | p с поправкой Холма (односторонний критерий V7) |", "|---|---|---|---|---|---|---|---|"]
    for k, (m, d, se, p) in res["versus_best_classical"].items():
        e = res["versus_mlp"][k]
        L.append(f"| {k} | {NAMES[m]} | {d:+.4f} ± {se:.4f} | {p:.1e} | {e[0]:+.4f} ± {e[1]:.4f} | {e[2]:.1e} | {NAMES[res['versus_best_standard'][k][0]]} | {res['holm']['advantage'][k]:.1e} |")
    L += ["", "## Что даёт каждая часть слоя (полная сеть минус урезанная, " + str(big) + " серий)", "", "| Задача | без маршрутизаторов | без кривой |", "|---|---|---|"]
    for t in cfg["ablation_tasks"]:
        L.append(f"| {t} | " + " | ".join("{:+.4f} ± {:.4f}".format(*res["ablations"][f"{t}/{a}"][:2]) for a in ("axis_no_routers", "axis_no_curve")) + " |")
    L += ["", "## Выбранные настройки и разброс по инициализациям", "", "| Задача / обучение | MLP | сеть AxisManifold | MLP, отдельные запуски | сеть, отдельные запуски |", "|---|---|---|---|---|"]
    for t, r in res["tasks"].items():
        for n in sizes:
            a, b = r["methods"][f"mlp/{n}"], r["methods"][f"axis_network/{n}"]
            f = lambda v: ", ".join(f"{x:.3f}" for x in v)                                # noqa: E731
            L.append(f"| {t}/{n} | {a['setting']} ({a['parameters']}) | {b['setting']} ({b['parameters']}) | {f(a['single_runs'])} | {f(b['single_runs'])} |")
    L += ["", "Настройка: ширина, шаг обучения, затухание весов; в скобках число параметров.", "", f"SHA-256 оценок до вскрытия меток: `{res['scores_sha256']}`; законов до и после анализа: `{res['laws_sha256'][0][:16]}…` = `{res['laws_sha256'][1][:16]}…`."]
    return "\n".join(L + ["", "![analysis](analysis.png)", ""])


if __name__ == "__main__":
    common.study_main(__doc__, run, report, figures)
