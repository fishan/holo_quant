"""Human-readable report of the decoding experiment: Markdown tables and PNG figures.

Built from ``decoding_report.json`` (and, for score histograms, from the saved score and label
files). Figures need matplotlib; without it only the Markdown report is written.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..data.storage import load_arrays

# reference palette (light chart surface): first three categorical slots validate all-pairs
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SERIES = {"primary": "#2a78d6", "counts_llr": "#eb6834", "features_lda": "#1baf7a"}
SERIES_LABEL = {"counts_llr": "счётчики (LLR)", "features_lda": "статистики (LDA)"}

OUTCOME_TEXT = {
    "no_signal": "СИГНАЛА НЕТ: выбор Алисы не декодируется из данных Боба (эквивалентность доказана, контроли пройдены)",
    "signal_detected": "СИГНАЛ ОБНАРУЖЕН и воспроизведён (требует разбора: в корректной симуляции КМ невозможен)",
    "unreplicated_signal": "отклонение не воспроизвелось в повторной серии",
    "inconclusive": "НЕОПРЕДЕЛЁННО (не выполнены проверки валидности или не доказана эквивалентность)",
    "partial_run": "частичный запуск: решение по предрегистрации не принимается",
}


def _f(x, digits: int = 3) -> str:
    if x is None:
        return "—"
    if isinstance(x, (bool, np.bool_)):
        return "да" if x else "нет"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    if not np.isfinite(x):
        return "∞"
    if x != 0 and (abs(x) < 10 ** -digits or abs(x) >= 1e5):
        return f"{x:.2e}"
    return f"{x:.{digits}f}"


def _p(x) -> str:
    return "—" if x is None else (f"{x:.2g}" if x >= 1e-3 else f"{x:.1e}")


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out + [""]


def _holm_lookup(family: dict) -> dict[str, dict]:
    return {r["test"]: r for r in family.get("holm_primary", [])}


def _secondary_range(evals: dict, primary: str) -> str:
    cubes = [v["auc"] for k, v in evals.items() if k.startswith("cube[") and k != primary and "][" not in k]
    return f"{min(cubes):.3f}–{max(cubes):.3f}" if cubes else "—"


def write_markdown(report: dict, path: Path | str, figures: dict[str, str] | None = None) -> Path:
    path = Path(path)
    figures = figures or {}
    pr = report["preregistration"]
    primary = report["primary_decoder"]
    fams = report["families"]
    delta = pr["content"]["statistics"]["equivalence_delta_auc"]
    alpha = pr["content"]["statistics"]["alpha"]
    lines = [f"# Отчёт декодирования: {report['run_id']}", ""]
    dec = report["decision"]
    lines += [f"**Итог по правилам предрегистрации:** {OUTCOME_TEXT.get(dec['outcome'], dec['outcome'])}", ""]
    lines += [f"- Предрегистрация: `{pr['sha256'][:16]}` — **{pr['status']}** ({'; '.join(pr['notes'])})",
              f"- Основной декодер: `{primary}`; α = {alpha} (Холм внутри семейства); TOST: |AUC − 0.5| < {delta}",
              f"- Кодировщик `{report['encoder_hash']}`, окно W = {pr['content']['data']['window_size']}; "
              f"время {report['runtime_s'] / 60:.1f} мин", ""]

    if report.get("validity"):
        lines += ["## Проверки валидности", ""]
        texts = pr["content"]["validity_checks"]
        rows = []
        for key, chk in report["validity"].items():
            detail = {k: v for k, v in chk.items() if k not in ("passed", "detail")}
            rows.append([key, "пройдена" if chk["passed"] else "**НЕ пройдена**", texts[key]["text"],
                         ", ".join(f"{k} = {_f(v, 4)}" for k, v in detail.items())])
        lines += _table(["", "статус", "условие", "значения"], rows)

    def contrast_rows(fam: dict, with_secondary: bool) -> list[list[str]]:
        holm = _holm_lookup(fam)
        rows = []
        for c in fam["contrasts"]:
            ev = c["evaluations"]
            e = ev[primary]
            h = holm.get(c["key"], {})
            row = [c["key"].split("__")[-1], f"{e['auc']:.4f} ± {e['auc_se']:.4f}", _p(e["p_perm"]), _p(h.get("p_holm")),
                   _f(e["equivalent_to_chance"]), _f(e["equivalence_margin"], 3)]
            row += [_f(ev[b]["auc"], 3) if b in ev else "—" for b in ("counts_llr", "features_lda")]
            if with_secondary:
                row.append(_secondary_range(ev, primary))
            rows.append(row)
        return rows

    header = ["контраст", "AUC (основной)", "p_perm", "p_Holm", "≈ 0.5 (TOST)", "граница TOST", "счётчики", "LDA"]
    if "E1_unconditional" in fams:
        lines += ["## E1 — основная гипотеза: безусловные данные Боба", "",
                  "Калибровочная и тестовая серии независимы; Алиса применяет одно из двух действий в каждом блоке из W пар.", ""]
        lines += _table(header + ["прочие кубы (min–max)"], contrast_rows(fams["E1_unconditional"], True))
        lines += _train_permutation_lines(fams["E1_unconditional"])
        if "e1_auc" in figures:
            lines += [f"![E1]({figures['e1_auc']})", ""]
    if "E1_replication" in fams:
        lines += ["### Повтор отвергнутых контрастов (seed replication)", ""]
        lines += _table(header, contrast_rows(fams["E1_replication"], False))
    if "E0_stored" in fams:
        lines += ["## E0 — проверка конвейера на сохранённых данных этапа 1", "",
                  "LocalEngine: данные Боба не зависят от меток структурно; любое отклонение означало бы утечку в конвейере анализа.", ""]
        lines += _table(header, contrast_rows(fams["E0_stored"], False))

    if "E2_positive_controls" in fams:
        lines += ["## E2 — позитивные контроли (синтетические утечки)", ""]
        rows = []
        for c in fams["E2_positive_controls"]["contrasts"]:
            ev, m = c["evaluations"], c["meta"]
            abl = [k for k in ev if "][" in k]
            rows.append([m["leak"], _f(m["effect"], 4), _f(m["theory_auc_optimal"]), f"{ev[primary]['auc']:.3f}", _p(ev[primary]["p_perm"]),
                         _f(ev.get("counts_llr", {}).get("auc")), _f(ev.get("features_lda", {}).get("auc")),
                         ", ".join(f"{k.split('][')[-1].rstrip(']')} {ev[k]['auc']:.3f}" for k in abl) or "—"])
        lines += _table(["утечка", "эффект", "AUC теор. (оптимум)", "AUC (основной)", "p_perm", "счётчики", "LDA",
                         "кубы на подмножестве блоков"], rows)
        lines += _train_permutation_lines(fams["E2_positive_controls"])
        for key in ("e2_auc", "e2_hist"):
            if key in figures:
                lines += [f"![{key}]({figures[key]})", ""]
        sens = report.get("sensitivity") or {}
        if sens.get("leaks"):
            lines += ["### Чувствительность: минимальный обнаружимый эффект", "",
                      f"d' = k·эффект; ε_min — эффект, обнаруживаемый с мощностью {sens['power']} при α = {sens['alpha']} "
                      f"(двусторонний тест), N окон на класс. Эффективность = (k / k_опт)².", ""]
            grid = list(sens["n_per_class_grid"])
            show = [n for n in grid if n in (100, 1000, 10000)] or grid[:3]
            rows = []
            for kind, entry in sens["leaks"].items():
                rows.append([kind, "оптимум (теория)", _f(entry["optimal"]["k"], 2), "1"] +
                            [_f(entry["optimal"]["min_effect"][grid.index(n)], 4) for n in show])
                for name in [primary, "counts_llr", "features_lda"]:
                    d = entry["decoders"].get(name)
                    if d:
                        rows.append([kind, name, _f(d["k"], 2), _f(d["efficiency_vs_optimal"], 2)] +
                                    [_f(d["min_effect"][grid.index(n)], 4) for n in show])
            lines += _table(["утечка", "декодер", "k", "эффективность"] + [f"ε_min (N = {int(n)})" for n in show], rows)
            if "e2_sensitivity" in figures:
                lines += [f"![sensitivity]({figures['e2_sensitivity']})", ""]

    if "E3_noise" in fams:
        lines += ["## E3 — шум: условные и безусловные данные", ""]
        cond = [c for c in fams["E3_noise"]["contrasts"] if c["meta"]["conditional"]]
        unc = [c for c in fams["E3_noise"]["contrasts"] if not c["meta"]["conditional"]]
        if cond:
            lines += ["Условные окна: события Боба, сгруппированные по исходу Алисы (Алиса измеряет Z) — требуют её классических данных.", ""]
            rows = [[_f(c["meta"]["p"], 2), _f(c["meta"]["theory_auc_optimal"]), f"{c['evaluations'][primary]['auc']:.4f}",
                     _f(c["evaluations"].get("counts_llr", {}).get("auc"), 4)] for c in cond]
            lines += _table(["деполяризация p (Боб)", "AUC теор. (счётчики)", "AUC (основной)", "AUC счётчики"], rows)
        if unc:
            lines += ["Безусловные окна (только данные Боба), контраст M_Z / M_X:", ""]
            lines += _table(header, contrast_rows({"contrasts": unc, "holm_primary": fams["E3_noise"]["holm_primary"]}, False))
        if "e3_noise" in figures:
            lines += [f"![E3]({figures['e3_noise']})", ""]

    if "E4_classical" in fams:
        lines += ["## E4 — классический контроль", ""]
        lines += _table(header + ["прочие кубы (min–max)"], contrast_rows(fams["E4_classical"], True))

    lines += ["## Как читать", "",
              "- AUC = 0.5 — декодер не отличает классы лучше случайного; p_perm — перестановочный тест тестовых меток.",
              "- «≈ 0.5 (TOST)» — доказана эквивалентность: |AUC − 0.5| меньше предрегистрированной границы.",
              "- `cube[fhrr/correlation]` математически совпадает с `centroid`: с точным FHRR-связыванием ключ куба сокращается.",
              "- Условные данные (E3, E4 source_conditional) используют исходы Алисы и поэтому не являются каналом связи.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _train_permutation_lines(fam: dict) -> list[str]:
    out = []
    for c in fam["contrasts"]:
        ctl = c.get("train_permutation_control")
        if ctl:
            aucs = np.asarray(ctl["aucs"], dtype=float)
            out.append(f"Контроль перестановки ОБУЧАЮЩИХ меток ({c['key']}, {ctl['n_permutations']} перестановок): "
                       f"среднее AUC = {ctl['mean']:.4f}, SD = {ctl['sd']:.4f}, диапазон {aucs.min():.3f}–{aucs.max():.3f}.")
    return out + [""] if out else []


# --------------------------------------------------------------------------- figures
def _arr(values) -> np.ndarray:
    """JSON values (None for non-finite numbers) as a float array with NaN gaps."""
    return np.array([np.nan if v is None else float(v) for v in values], dtype=float)


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=8, length=3, color=BASELINE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


def _series(primary: str) -> list[tuple[str, str, str]]:
    return [(primary, SERIES["primary"], f"основной {primary}"),
            ("counts_llr", SERIES["counts_llr"], SERIES_LABEL["counts_llr"]),
            ("features_lda", SERIES["features_lda"], SERIES_LABEL["features_lda"])]


# Secondary encoding: the primary decoder is a thick line with large round markers drawn
# UNDER thinner baselines (square / triangle markers), so coincident curves stay visible.
LINE_STYLE = [dict(lw=3.2, ms=7.5, marker="o", zorder=2), dict(lw=1.6, ms=5, marker="s", zorder=3),
              dict(lw=1.6, ms=5.5, marker="^", zorder=4)]


def _effect_axis(ax, values) -> None:
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(list(values)))
    ax.xaxis.set_major_formatter(matplotlib_formatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())


def matplotlib_formatter():
    from matplotlib.ticker import FuncFormatter

    return FuncFormatter(lambda v, _pos: f"{v:g}")


def make_figures(report: dict, out_dir: Path | str, results_dir: Path | str | None = None) -> dict[str, str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return {}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    primary = report["primary_decoder"]
    fams = report["families"]
    delta = report["preregistration"]["content"]["statistics"]["equivalence_delta_auc"]
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 9})
    figs: dict[str, str] = {}

    def save(fig, name: str) -> None:
        fig.patch.set_facecolor(SURFACE)
        fig.savefig(out_dir / f"{name}.png", dpi=150, bbox_inches="tight", facecolor=SURFACE)
        plt.close(fig)
        figs[name] = f"figures/{name}.png"

    # E1: AUC per contrast with 95 % CI and the equivalence band
    if "E1_unconditional" in fams:
        cs = fams["E1_unconditional"]["contrasts"]
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        _style(ax)
        x = np.arange(len(cs))
        ax.axhspan(0.5 - delta, 0.5 + delta, color=GRID, alpha=0.7, lw=0, label=f"граница эквивалентности ±{delta}")
        ax.axhline(0.5, color=BASELINE, lw=1)
        for j, (name, color, label) in enumerate(_series(primary)):
            pts = [(i, c["evaluations"][name]) for i, c in enumerate(cs) if name in c["evaluations"]]
            if not pts:
                continue
            xs = np.array([i for i, _ in pts]) + (j - 1) * 0.22
            ys = np.array([e["auc"] for _, e in pts])
            err = 1.96 * np.array([e["auc_se"] for _, e in pts])
            ax.errorbar(xs, ys, yerr=err, fmt="o", ms=5, color=color, ecolor=color, elinewidth=1.2, capsize=0, label=label,
                        markeredgecolor=SURFACE, markeredgewidth=1.0)
        ax.set_xticks(x, [c["key"].replace("_vs_", " / ") for c in cs], rotation=35, ha="right")
        ax.set_ylabel("AUC (95 % ДИ)")
        ax.set_title("E1: выбор Алисы по безусловным данным Боба", loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left", labelcolor=INK_2)
        lim = max(0.5 + delta + 0.03, max(abs(c["evaluations"][primary]["auc"] - 0.5) + 0.05 for c in cs) + 0.5)
        ax.set_ylim(1 - lim, lim)
        save(fig, "e1_auc")

    # E2: AUC vs effect for both leaks with the optimal-statistic theory
    if "E2_positive_controls" in fams:
        cs = fams["E2_positive_controls"]["contrasts"]
        kinds = [k for k in ("marginal", "correlation") if any(c["meta"]["leak"] == k for c in cs)]
        fig, axes = plt.subplots(1, len(kinds), figsize=(4.0 * len(kinds), 3.3), squeeze=False)
        titles = {"marginal": "утечка в маргиналах (ε)", "correlation": "утечка в корреляциях соседних исходов (q)"}
        for ax, kind in zip(axes[0], kinds):
            _style(ax)
            pts = [c for c in cs if c["meta"]["leak"] == kind]
            eff = np.array([c["meta"]["effect"] for c in pts])
            ax.plot(eff, _arr([c["meta"]["theory_auc_optimal"] for c in pts]), ls="--", color=INK_2, lw=1.2, label="оптимум (теория)")
            for (name, color, label), st in zip(_series(primary), LINE_STYLE):
                ys = [c["evaluations"][name]["auc"] for c in pts if name in c["evaluations"]]
                if len(ys) == len(pts):
                    ax.plot(eff, _arr(ys), color=color, label=label, markeredgecolor=SURFACE, markeredgewidth=1.0, **st)
            ax.axhline(0.5, color=BASELINE, lw=1)
            _effect_axis(ax, eff)
            ax.set_xlabel("сила утечки")
            ax.set_ylabel("AUC")
            ax.set_ylim(0.4, 1.02)
            ax.set_title(titles[kind], loc="left", fontsize=9.5)
        axes[0][0].legend(frameon=False, fontsize=7.5, loc="upper left", labelcolor=INK_2)
        save(fig, "e2_auc")

        sens = report.get("sensitivity") or {}
        if sens.get("leaks"):
            n = np.asarray(sens["n_per_class_grid"], dtype=float)
            fig, axes = plt.subplots(1, len(sens["leaks"]), figsize=(4.0 * len(sens["leaks"]), 3.3), squeeze=False)
            for ax, (kind, entry) in zip(axes[0], sens["leaks"].items()):
                _style(ax)
                ax.plot(n, _arr(entry["optimal"]["min_effect"]), ls="--", color=INK_2, lw=1.2, label="оптимум (теория)")
                for (name, color, label), st in zip(_series(primary), LINE_STYLE):
                    d = entry["decoders"].get(name)
                    if d and d["k"] and d["k"] > 0:
                        ax.plot(n, _arr(d["min_effect"]), color=color, label=label, markeredgecolor=SURFACE,
                                markeredgewidth=1.0, **st)
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlabel(f"окон на класс (по {sens['window_size']} пар)")
                ax.set_ylabel("минимальный обнаружимый эффект")
                ax.set_title(titles.get(kind, kind), loc="left", fontsize=9.5)
            axes[0][0].legend(frameon=False, fontsize=7.5, labelcolor=INK_2)
            save(fig, "e2_sensitivity")

    # E3: conditional AUC vs Bob's depolarizing p, unconditional at the same panel scale
    if "E3_noise" in fams:
        cond = [c for c in fams["E3_noise"]["contrasts"] if c["meta"]["conditional"]]
        if cond:
            fig, ax = plt.subplots(figsize=(5.2, 3.3))
            _style(ax)
            p = np.array([c["meta"]["p"] for c in cond])
            ax.plot(p, _arr([c["meta"]["theory_auc_optimal"] for c in cond]), ls="--", color=INK_2, lw=1.2, label="оптимум (теория)")
            for (name, color, label), st in zip(_series(primary), LINE_STYLE):
                ys = [c["evaluations"][name]["auc"] for c in cond if name in c["evaluations"]]
                if len(ys) == len(cond):
                    ax.plot(p, _arr(ys), color=color, label=label, markeredgecolor=SURFACE, markeredgewidth=1.0, **st)
            ax.axhline(0.5, color=BASELINE, lw=1)
            ax.set_xlabel("деполяризация на стороне Боба, p")
            ax.set_ylabel("AUC")
            ax.set_ylim(0.4, 1.02)
            ax.set_title("E3: условные данные (по исходу Алисы)", loc="left", fontsize=10)
            ax.legend(frameon=False, fontsize=7.5, loc="lower left", labelcolor=INK_2)
            save(fig, "e3_noise")

    # score distributions: a null contrast vs a positive control (needs saved scores)
    if results_dir is not None:
        pairs = [("E1_unconditional", "I_vs_X", "E1 I / X (нуль)"), ("E2_positive_controls", "marginal_0.01", "утечка ε = 0.01")]
        loaded = []
        for fam, key, title in pairs:
            s_path = Path(results_dir) / "scores" / fam / f"{key}.npz"
            l_path = Path(results_dir) / "labels" / fam / f"{key}.npz"
            if s_path.exists() and l_path.exists():
                s, lab = load_arrays(s_path), load_arrays(l_path)["labels"]
                names = s["score_names"].tolist()
                if primary in names:
                    loaded.append((title, s["scores"][names.index(primary)], lab))
        if loaded:
            fig, axes = plt.subplots(1, len(loaded), figsize=(4.0 * len(loaded), 3.0), squeeze=False)
            for ax, (title, sc, lab) in zip(axes[0], loaded):
                _style(ax)
                bins = np.histogram_bin_edges(sc, bins=40)
                for cls, color, label in ((0, SERIES["primary"], "класс 0"), (1, SERIES["counts_llr"], "класс 1")):
                    ax.hist(sc[lab == cls], bins=bins, histtype="step", lw=1.8, color=color, label=label)
                ax.set_xlabel("−ΔR основного декодера")
                ax.set_ylabel("окон")
                ax.set_title(title, loc="left", fontsize=9.5)
            axes[0][0].legend(frameon=False, fontsize=7.5, labelcolor=INK_2)
            save(fig, "e2_hist")
    return figs


def write_report(report: dict, results_dir: Path | str) -> dict[str, str]:
    """decoding_report.md + figures/ in the run's results directory."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures = make_figures(report, results_dir / "figures", results_dir)
    md = write_markdown(report, results_dir / "decoding_report.md", figures)
    return {"markdown": str(md), **{k: str(results_dir / v) for k, v in figures.items()}}
