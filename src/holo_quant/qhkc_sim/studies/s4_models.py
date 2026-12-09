"""Stage S4 of QHKC-sim v2: alternative physical models with explicit premises (exploratory).

    python -m holo_quant.qhkc_sim.studies.s4_models --config configs/qhkc_sim_s4.json
        --out reports/QHKC_sim_S4

M1  Bell boxes of every model (standard QM, collapse, nonlinear with two rules, Toner–Bacon in and
    out of equilibrium, PR box, white noise, labelled signalling box): CHSH, no-signalling, locality
M2  the S3 Alice -> Bob analyser on the same scenario for every state-based model
M3  nonlinear model: dose-response against the analytic Gisin signal; what the experimental bound
    on such terms implies for the number of pairs
M4  collapse model: jump unravelling vs GKSL; Alice's premeasurement with a collapsing pointer;
    GRW rates of physical objects
M5  Toner–Bacon: Bob's marginal and the correlator vs the non-equilibrium parameter
M6  GPT: noisy PR boxes and the local polytope

Predictions are in the config (written before the run) and checked by ``evaluate``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

from ..analysis import AliceBobStudy
from ..comparator import compare_boxes, compare_states, scenario_box
from ..correlations import trace_distance
from ..evolution import Scenario, average, run as run_scenario
from ..interaction import Protocol
from ..measurement import pauli_measurement
from ..models import StandardQM
from ..models.collapse import CollapseModel, grw_rate, unravel
from ..models.gpt import mixture, pr_box, signalling_box, white_noise
from ..models.hidden_variable import TonerBacon
from ..models.nonlinear import NonlinearQM
from ..operators import X, Y, Z
from ..sampling import stream
from ..states import bell, bloch, fock, product
from . import s3_alice_bob as s3

ROOT = s3.ROOT
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)


def load_config(path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for s in cfg["seeds"]:
        if s in s3.RESERVED_SEEDS or not 5101 <= s <= 5199:
            raise ValueError(f"seed {s} is outside the QHKC exploratory range 5101-5199")
    cfg["_catalog"] = s3.load_config(ROOT / cfg.get("catalog_config", "configs/qhkc_sim_s3.json"))
    return cfg


def _pair_scenario() -> Scenario:
    return Scenario(bell(), protocols=[Protocol("A", ("A",)), Protocol("B", ("B",))], label="phi_plus")


def state_models(cfg: dict) -> dict:
    g, e = cfg["collapse"]["gamma"], cfg["nonlinear"]["epsilon"]
    return {"standard": StandardQM(), "collapse": CollapseModel({"A": g, "B": g}),
            "nonlinear_branchwise": NonlinearQM(e, "B", cfg["nonlinear"]["axis"], "branchwise"),
            "nonlinear_reduced": NonlinearQM(e, "B", cfg["nonlinear"]["axis"], "reduced")}


# =========================================================================== M1
def m1(cfg: dict) -> dict:
    b = cfg["bell"]
    scen = _pair_scenario()
    out = {}
    for fam, axes in b["families"].items():
        boxes = {}
        for key, model in state_models(cfg).items():
            boxes[key] = (scenario_box(model, scen, axes["alice"], axes["bob"], b["t_alice"], b["t_bob"],
                                       max_step=cfg["max_step"]), 0.0)
        n = cfg["toner_bacon"]["n"]
        for delta in (0.0, 0.6):
            tb = TonerBacon(delta)
            boxes[f"toner_bacon_delta={delta:g}"] = tb.box(axes["alice"], axes["bob"], n,
                                                         stream(cfg["seeds"][0], "M1", fam, delta))
        boxes["pr_box"] = (pr_box(), 0.0)
        boxes["white_noise"] = (white_noise(), 0.0)
        boxes["signalling_control"] = (signalling_box(1.0), 0.0)
        out[fam] = compare_boxes(boxes)
    return out


# =========================================================================== M2
def m2(cfg: dict) -> dict:
    cat = cfg["_catalog"]
    acts_all = s3.alice_actions(cat)
    acts = {n: acts_all[n] for n in cfg["alice_bob"]["actions"]}
    scen = s3.base_scenario(cat, bell(), "ideal")
    return compare_states(scen, acts, "idle", cfg["alice_bob"]["times"], state_models(cfg), max_step=cfg["max_step"],
                          tol=cfg["tol"])


# =========================================================================== M3
def m3(cfg: dict) -> dict:
    c = cfg["nonlinear"]
    rows, err = [], 0.0
    for eps in c["epsilons"]:
        for deg in c["angles_deg"]:
            th = math.radians(deg)
            ax = (math.sin(th), 0.0, math.cos(th))
            sc = _pair_scenario().with_protocol(Protocol("A", ("A",), operations=[(0.0, pauli_measurement(ax), "A", "m")]))
            trees = NonlinearQM(eps, "B", c["axis"], "branchwise").branches(sc, c["times"], max_step=cfg["max_step"])
            y = [average(t).ptrace("B").expectation(Y) for t in trees]
            an = [math.sin(th) * math.sin(2 * eps * math.cos(th) * t) for t in c["times"]]
            e = max(abs(u - v) for u, v in zip(y, an))
            err = max(err, e)
            rows.append({"epsilon": eps, "angle_deg": deg, "sigma_y": y, "analytic": an, "error": e})
    ph = c["physical"]
    eps_phys = ph["relative_bound"] * 2 * math.pi * ph["transition_hz"]
    phys = {"epsilon_per_s": eps_phys, "source": ph["source"]}
    for t in (1.0, 1e3, 3.15e7):
        shift = abs(math.sin(math.pi / 4) * math.sin(2 * eps_phys * math.cos(math.pi / 4) * t))   # |delta <sigma_y>|
        phys[f"t={t:g}s"] = {"bob_mean_shift": shift, "pairs_for_z_sigma": (ph["z_sigma"] / shift) ** 2 if shift else math.inf}
    return {"grid": rows, "max_error": err, "times": c["times"], "physical_bound": phys}


# =========================================================================== M4
def m4(cfg: dict) -> dict:
    c = cfg["collapse"]
    u = c["unravel"]
    res: dict = {}
    sc = Scenario(bloch((1.0, 0.0, 0.0), "A"), protocols=[Protocol("A", ("A",))])
    sc = CollapseModel({"A": u["gamma"]}).scenario(sc)
    exact = run_scenario(sc, [0.0, u["t_end"]]).states[-1]
    psi0 = np.array([1.0, 1.0]) / math.sqrt(2)
    rho_mc = unravel(sc, psi0, u["t_end"], u["n_traj"], stream(cfg["seeds"][0], "M4", "unravel"), u["dt"])
    res["unravel"] = {"trace_distance": trace_distance(rho_mc, exact.matrix), "bound": 6 / math.sqrt(u["n_traj"]),
                      "exact_coherence": float(abs(exact.matrix[0, 1])), "mc_coherence": float(abs(rho_mc[0, 1])),
                      "analytic_coherence": 0.5 * math.exp(-u["gamma"] * u["t_end"])}
    # premeasurement with a collapsing pointer PA (Alice's apparatus)
    init = product(bell(), fock("PA", 1, 0))
    base = Scenario(init, protocols=[Protocol("A", ("A", "PA")), Protocol("B", ("B",))], label="M4b")
    hh = np.kron((X + Z) / math.sqrt(2), np.eye(2))
    acts = {"idle": Protocol("A", ("A", "PA")),
            "premeasure_z": Protocol("A", ("A", "PA"), operations=[(0.5, CNOT, ("A", "PA"), "premeasure_z")]),
            "premeasure_x": Protocol("A", ("A", "PA"), operations=[(0.5, hh @ CNOT @ hh, ("A", "PA"), "premeasure_x")])}
    times = [0.0, 0.5, 1.0, 2.0]
    pre = {}
    for key, model in (("collapse_pointer", CollapseModel({"PA": c["pointer_gamma"]})), ("standard", StandardQM())):
        r = AliceBobStudy(base, acts, reference="idle", times=times, model=model, tol=cfg["tol"]).analyze()
        pre[key] = {n: {"category": a["classification"]["category"], "max_d_bob": a["classification"]["max"]["d_bob"],
                        "max_d_ab": a["classification"]["max"]["d_ab"], "mi_final": a["state"][-1]["mutual_information"]}
                    for n, a in r["actions"].items()}
    res["premeasurement"] = pre
    res["grw_rates"] = [{"label": e["label"], "n_nucleons": e["n"], "dx_m": e["dx"], "rate_per_s": grw_rate(e["n"], e["dx"]),
                         "collapse_time_s": 1 / grw_rate(e["n"], e["dx"]) if grw_rate(e["n"], e["dx"]) else math.inf}
                        for e in c["grw_examples"]]
    return res


# =========================================================================== M5
def m5(cfg: dict) -> dict:
    c = cfg["toner_bacon"]
    per_seed = c["n"] // len(cfg["seeds"])
    n = per_seed * len(cfg["seeds"])
    out = {"n": n, "by_delta": {}}
    for delta in c["deltas"]:
        tb = TonerBacon(delta)
        mean_b = np.zeros((len(c["alice_axes"]), len(c["bob_axes"])))
        corr = np.zeros_like(mean_b)
        for i, a in enumerate(c["alice_axes"]):
            for j, b in enumerate(c["bob_axes"]):
                A, B = [], []
                for seed in cfg["seeds"]:
                    x, y = tb.outcomes(a, b, per_seed, stream(seed, "M5", delta, i, j))
                    A.append(x)
                    B.append(y)
                A, B = np.concatenate(A), np.concatenate(B)
                mean_b[i, j], corr[i, j] = B.mean(), (A * B).mean()
        an = np.array([[-np.dot(np.array(a) / np.linalg.norm(a), np.array(b) / np.linalg.norm(b)) for b in c["bob_axes"]]
                       for a in c["alice_axes"]])
        se_corr = np.sqrt(np.clip(1 - an ** 2, 1e-12, None) / n)
        sig = float(np.max(mean_b.max(axis=0) - mean_b.min(axis=0)))
        out["by_delta"][f"{delta:g}"] = {
            "bob_mean": mean_b.round(6).tolist(), "correlator": corr.round(6).tolist(), "analytic_correlator": an.round(6).tolist(),
            "max_signalling": sig, "se_difference": math.sqrt(2.0 / n),
            "max_correlator_z": float(np.max(np.abs(corr - an) / se_corr)), "premises": list(tb.premises)}
    return out


# =========================================================================== M6
def m6(cfg: dict) -> dict:
    rows = []
    for v in cfg["gpt"]["visibilities"]:
        box = mixture([pr_box(), white_noise()], [v, 1 - v], f"PR v={v:g}")
        rows.append({"v": v, "chsh": box.chsh(), "signalling": max(box.signalling_a_to_b(), box.signalling_b_to_a()),
                     "local": box.is_local()})
    sig = [{"strength": s, "signalling_a_to_b": signalling_box(s).signalling_a_to_b()} for s in cfg["gpt"]["signalling_strengths"]]
    return {"noisy_pr": rows, "signalling_control": sig}


# =========================================================================== predictions
def evaluate(cfg: dict, R: dict) -> list[dict]:
    out = []
    tol = cfg["tol"]

    def add(pid, passed, values):
        spec = next(p for p in cfg["predictions"] if p["id"] == pid)
        out.append({"id": pid, "experiment": spec["experiment"], "statement": spec["statement"], "passed": bool(passed),
                    "values": values})

    if "M1" in R:
        M = R["M1"]
        ch, pr = M["chsh"], M["probe"]
        ns = lambda d: max(d["signalling_a_to_b"], d["signalling_b_to_a"])        # noqa: E731
        g = cfg["collapse"]["gamma"]
        v = {"standard_chsh": ch["standard"]["chsh"], "standard_local": ch["standard"]["local"],
             "standard_ns": max(ns(ch["standard"]), ns(pr["standard"])), "collapse_chsh": ch["collapse"]["chsh"],
             "collapse_chsh_analytic": math.sqrt(2) * (1 + math.exp(-g * cfg["bell"]["t_bob"])),
             "collapse_ns": max(ns(ch["collapse"]), ns(pr["collapse"])),
             "nonlinear_reduced_ns": max(ns(ch["nonlinear_reduced"]), ns(pr["nonlinear_reduced"]))}
        add("Q1", abs(v["standard_chsh"] - 2 * math.sqrt(2)) <= tol and not v["standard_local"] and v["standard_ns"] <= 1e-12
            and abs(v["collapse_chsh"] - v["collapse_chsh_analytic"]) <= tol and v["collapse_ns"] <= 1e-12
            and v["nonlinear_reduced_ns"] <= 1e-12, v)
        e, t = cfg["nonlinear"]["epsilon"], cfg["bell"]["t_bob"]
        an = abs(math.sin(math.pi / 4) * math.sin(2 * e * math.cos(math.pi / 4) * t)) / 2
        nb_c, nb_p = ch["nonlinear_branchwise"], pr["nonlinear_branchwise"]
        v = {"chsh_family_ns": ns(nb_c), "probe_a_to_b": nb_p["signalling_a_to_b"], "analytic": an,
             "probe_b_to_a": nb_p["signalling_b_to_a"], "chsh_family_chsh": nb_c["chsh"]}
        add("Q2", v["chsh_family_ns"] <= 1e-12 and abs(v["probe_a_to_b"] - an) <= 1e-6 and v["probe_b_to_a"] <= 1e-12, v)
        eq, ne = ch["toner_bacon_delta=0"], ch["toner_bacon_delta=0.6"]
        v = {"tb_eq_ns": ns(eq), "tb_eq_6se": 6 * eq["mc_se_entry"] * 2, "tb_eq_chsh": eq["chsh"],
             "tb_noneq_a_to_b": ne["signalling_a_to_b"], "pr_chsh": ch["pr_box"]["chsh"], "pr_ns": ns(ch["pr_box"]),
             "pr_local": ch["pr_box"]["local"], "white_local": ch["white_noise"]["local"],
             "signalling_control": ch["signalling_control"]["signalling_a_to_b"]}
        add("Q3", v["tb_eq_ns"] <= v["tb_eq_6se"] and abs(abs(v["tb_eq_chsh"]) - 2 * math.sqrt(2)) <= 6 * 4 * eq["mc_se_entry"] * 2
            and v["tb_noneq_a_to_b"] > v["tb_eq_6se"] and abs(v["pr_chsh"] - 4) <= 1e-12 and v["pr_ns"] <= 1e-12
            and not v["pr_local"] and v["white_local"] and abs(v["signalling_control"] - 1.0) <= 1e-12, v)
    if "M2" in R:
        M = R["M2"]
        lin = max(a["max"]["d_bob"] for k in ("standard", "collapse", "nonlinear_reduced") for a in M[k]["actions"].values())
        cats = {a["category"] for k in ("standard", "collapse", "nonlinear_reduced") for a in M[k]["actions"].values()}
        nb = M["nonlinear_branchwise"]["actions"]
        # audit 2026-12: the branchwise model now declares its channel, so its signalling actions are classified
        # "observer_changed_via_model_channel" (the run at 4a22c7e called them "..._WITHOUT_flagged_channel");
        # the substance of Q4 (which actions change Bob's state) is unchanged
        sig = sorted(n for n, a in nb.items() if a["category"] in ("observer_changed_WITHOUT_flagged_channel",
                                                                    "observer_changed_via_model_channel"))
        rest = max(a["max"]["d_bob"] for n, a in nb.items() if n not in sig) if len(sig) < len(nb) else 0.0
        v = {"linear_models_max_d_bob": lin, "linear_models_categories": sorted(cats), "branchwise_signalling_actions": sig,
             "branchwise_signal_d_bob": {n: nb[n]["max"]["d_bob"] for n in sig}, "branchwise_others_max_d_bob": rest}
        add("Q4", lin <= 1e-10 and cats <= {"no_change", "joint_only"} and sig == ["measure_xz45"]
            and nb["measure_xz45"]["max"]["d_bob"] > 1e-3 and rest <= 1e-10, v)
    if "M3" in R:
        M = R["M3"]
        zeros = max(abs(x) for r in M["grid"] if r["angle_deg"] in (0, 90) or r["epsilon"] == 0 for x in r["sigma_y"])
        add("Q5", M["max_error"] <= tol and zeros <= tol, {"max_error": M["max_error"], "max_at_zero_cases": zeros})
    if "M4" in R:
        M = R["M4"]
        pc = M["premeasurement"]["collapse_pointer"]
        v = {"unravel_distance": M["unravel"]["trace_distance"], "bound": M["unravel"]["bound"],
             "premeasure_max_d_bob": max(a["max_d_bob"] for a in pc.values()),
             "premeasure_min_d_ab": min(a["max_d_ab"] for n, a in pc.items() if n != "idle")}
        add("Q6", v["unravel_distance"] <= v["bound"] and v["premeasure_max_d_bob"] <= 1e-10 and v["premeasure_min_d_ab"] > 1e-3, v)
    if "M5" in R:
        M = R["M5"]["by_delta"]
        z = max(d["max_correlator_z"] for d in M.values())
        sigs = [M[k]["max_signalling"] for k in sorted(M, key=float)]
        se = M["0"]["se_difference"]
        v = {"max_correlator_z": z, "signalling_by_delta": dict(zip(sorted(M, key=float), sigs)), "six_se": 6 * se}
        add("Q7", z <= 6 and sigs[0] <= 6 * se and all(s > 6 * se for s in sigs[1:]) and all(np.diff(sigs[1:]) > 0), v)
    if "M6" in R:
        rows = R["M6"]["noisy_pr"]
        ok = all(abs(r["chsh"] - 4 * r["v"]) <= 1e-12 and r["signalling"] <= 1e-12 and r["local"] == (r["v"] <= 0.5)
                 for r in rows)
        add("Q8", ok, {"rows": rows})
    return out


# =========================================================================== report and CLI
def report_markdown(cfg: dict, R: dict, preds: list[dict], meta: dict) -> str:
    f = s3._fmt
    L = ["# QHKC-sim S4 — альтернативные модели (исследовательский прогон)", "",
         f"Конфигурация `{meta['config']}` (sha256 `{meta['config_sha256'][:16]}…`), коммит `{meta['git_commit']}`, "
         f"время {meta['elapsed_s']:.0f} с. Отчёт сгенерирован автоматически; разбор — в README.md.", "",
         "## Предсказания (записаны до прогона)", "", "| ID | Эксп. | Итог | Ключевые значения |", "|---|---|---|---|"]
    for p in preds:
        vals = "; ".join(f"{k} = {f(v)}" for k, v in p["values"].items() if not isinstance(v, (dict, list)))
        L.append(f"| {p['id']} | {p['experiment']} | {'подтверждено' if p['passed'] else '**не подтверждено**'} | {vals} |")
    if "M1" in R:
        L += ["", "## M1 — ящики Белла (Алиса в t = 0, Боб в t = 1)", ""]
        for fam, table in R["M1"].items():
            L += [f"### семейство настроек `{fam}`", "", "| модель | CHSH | сигнал A→B | сигнал B→A | локален | SE МК |",
                  "|---|---|---|---|---|---|"]
            for k, d in table.items():
                L.append(f"| {k} | {d['chsh']:.4f} | {d['signalling_a_to_b']:.2e} | {d['signalling_b_to_a']:.2e} | "
                         f"{f(d['local'])} | {d['mc_se_entry']:.1e} |")
            L.append("")
    if "M2" in R:
        L += ["## M2 — анализатор Alice → Bob для моделей с состояниями", "",
              "| действие | " + " | ".join(R["M2"]) + " |", "|---|" + "---|" * len(R["M2"])]
        names = list(next(iter(R["M2"].values()))["actions"])
        for n in names:
            L.append(f"| {n} | " + " | ".join(f"{R['M2'][m]['actions'][n]['category']} ({R['M2'][m]['actions'][n]['max']['d_bob']:.1e})"
                                              for m in R["M2"]) + " |")
        L.append("")
    if "M3" in R:
        M = R["M3"]
        L += ["## M3 — нелинейная модель: доза–эффект", "", f"Макс. отклонение ⟨σ_y⟩_B от sin θ · sin(2ε cos θ t): "
              f"{M['max_error']:.1e} на {len(M['grid'])} комбинациях (ε, θ) × {len(M['times'])} моментов.", "",
              f"Экспериментальная граница ({M['physical_bound']['source']}): ε ≈ {M['physical_bound']['epsilon_per_s']:.2e} с⁻¹.", "",
              "| время | сдвиг ⟨σ_y⟩ Боба | пар для 5σ |", "|---|---|---|"]
        for k, v in M["physical_bound"].items():
            if k.startswith("t="):
                L.append(f"| {k} | {v['bob_mean_shift']:.2e} | {v['pairs_for_z_sigma']:.1e} |")
        L.append("")
    if "M4" in R:
        M = R["M4"]
        u = M["unravel"]
        L += ["## M4 — модель коллапса", "",
              f"Раскрутка скачками: D(среднее траекторий, ГКСЛ) = {u['trace_distance']:.3g} (граница {u['bound']:.3g}); "
              f"когерентность {u['mc_coherence']:.4f} против {u['exact_coherence']:.4f} (аналитика {u['analytic_coherence']:.4f}).", "",
              "| модель | действие | категория | d_ab | d_bob | I(A:B) в конце |", "|---|---|---|---|---|---|"]
        for m, acts in M["premeasurement"].items():
            for n, a in acts.items():
                L.append(f"| {m} | {n} | {a['category']} | {a['max_d_ab']:.3g} | {a['max_d_bob']:.1e} | {a['mi_final']:.3f} |")
        L += ["", "| объект | Γ_GRW, с⁻¹ | время коллапса, с |", "|---|---|---|"]
        for r in M["grw_rates"]:
            L.append(f"| {r['label']} | {r['rate_per_s']:.2e} | {r['collapse_time_s']:.2e} |")
        L.append("")
    if "M5" in R:
        L += ["## M5 — Toner–Bacon вне равновесия", "", "| δ | макс. зависимость ⟨B⟩ от оси Алисы | 6 SE | макс. |z| коррелятора |",
              "|---|---|---|---|"]
        for k, d in R["M5"]["by_delta"].items():
            L.append(f"| {k} | {d['max_signalling']:.4f} | {6 * d['se_difference']:.4f} | {d['max_correlator_z']:.2f} |")
        L.append("")
    if "M6" in R:
        L += ["## M6 — шумные PR-ящики", "", "| v | CHSH | сигнал | локален |", "|---|---|---|---|"]
        for r in R["M6"]["noisy_pr"]:
            L.append(f"| {r['v']:g} | {r['chsh']:.3f} | {r['signalling']:.1e} | {f(r['local'])} |")
        L.append("")
    return "\n".join(L) + "\n"


RUNNERS = {"M1": m1, "M2": m2, "M3": m3, "M4": m4, "M5": m5, "M6": m6}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/qhkc_sim_s4.json")
    ap.add_argument("--out", default="reports/QHKC_sim_S4")
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    out = Path(args.out)
    targets = [out / "s4_results.json", out / "s4_report.md"]
    if any(t.exists() for t in targets):
        print(f"refusing to overwrite existing results in {out}", file=sys.stderr)
        return 2
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    t0 = time.time()
    R, timing = {}, {}
    for key, fn in RUNNERS.items():
        if only and key not in only:
            continue
        t = time.time()
        R[key] = fn(cfg)
        timing[key] = time.time() - t
        print(f"{key}: {timing[key]:.1f} s", flush=True)
    R["_timing_s"] = timing
    preds = evaluate(cfg, R)
    meta = {"config": str(cfg_path).replace("\\", "/"), "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
            "git_commit": s3._git_commit(), "elapsed_s": time.time() - t0, "python": sys.version.split()[0],
            "numpy": np.__version__, "platform": platform.platform(), "only": only or list(RUNNERS),
            "models": {k: m.describe() for k, m in state_models(cfg).items()}}
    out.mkdir(parents=True, exist_ok=True)
    targets[0].write_text(json.dumps(s3._jsonable({"meta": meta, "predictions": preds, "results": R}), ensure_ascii=False,
                                     indent=1), encoding="utf-8", newline="\n")
    targets[1].write_text(report_markdown(cfg, R, preds, meta), encoding="utf-8", newline="\n")
    for p in preds:
        print(f"{p['id']} {p['experiment']}: {'PASS' if p['passed'] else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
