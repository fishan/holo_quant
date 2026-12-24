"""Stage B of the v3 validation: qhkc_sim (E0) against independent engines (R1 QuTiP, R2 dilation, R2-MC).

    PYTHONPATH=src python -m holo_quant.qhkc_v3.stage_b --config configs/qhkc_sim_v3_stage_b.json --out DIR

Criteria come from the configuration (written before the registered run); the runner only evaluates them.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from ..qhkc_ref import compare as C
from ..qhkc_ref import spec as S
from ..qhkc_ref.scenarios import build_all
from . import check_seed

ENGINES = ("E0", "R1", "R2")


# ---------------------------------------------------------------------- analytic benchmarks
def analytic(spec: dict, result: dict) -> tuple[str, float]:
    """(kind, max |engine - exact formula|) for the benchmark named in the spec."""
    name = spec["analytic"]
    t = np.array(result["times"])
    st = result["states"]
    if name == "prep_concurrence":
        exact = np.where(t < 1, np.sin(np.pi * np.minimum(t, 1) / 2), 1.0)
        return "sqrt", float(np.max(np.abs([s["metrics"]["concurrence:A,B"] for s in st] - exact)))
    if name == "ad_concurrence_esd":
        psi = S.dec(spec["initial"]["data"]).real
        c, s_ = psi[0], psi[3]
        q2 = np.exp(-0.5 * t)
        exact = 2 * s_ * q2 * np.maximum(0.0, c - s_ * (1 - q2))
        return "sqrt", float(np.max(np.abs([s["metrics"]["concurrence:A,B"] for s in st] - exact)))
    rho_b = np.array([s["reduced"]["B"] for s in st])
    if name == "pseudomode_G":
        g0, lam = 5.0, 1.0
        d = np.sqrt(complex(lam ** 2 - 2 * g0 * lam))
        g = np.exp(-lam * t / 2) * (np.cosh(d * t / 2) + lam / d * np.sinh(d * t / 2))
        return "linear", float(np.max(np.abs(rho_b[:, 1, 1].real - np.abs(g) ** 2)))
    r0 = np.einsum("ajak->jk", S.initial_matrix(spec).reshape(2, 2, 2, 2))
    if name == "depolarizing_bloch":
        shrink = np.exp(-0.6 * t)
        exact = shrink[:, None, None] * r0 + (1 - shrink)[:, None, None] * np.eye(2) / 2
    elif name in ("dephasing_coherence", "phase_damping_events"):
        if name == "dephasing_coherence":
            f = np.exp(-0.25 * t)
        else:
            f = np.sqrt(1 - 0.3) ** sum((t >= tb).astype(int) for tb in (0.45, 0.75))
        exact = np.repeat(r0[None], t.size, axis=0).astype(complex)
        exact[:, 0, 1] *= f
        exact[:, 1, 0] *= f
    else:
        raise ValueError(f"unknown benchmark {name}")
    return "linear", float(np.max(np.abs(rho_b - exact)))


# ---------------------------------------------------------------------- one scenario, all engines
def run_scenario(job) -> dict:
    spec, cfg = job
    from ..qhkc_ref.engine_dilation import DilationEngine
    from ..qhkc_ref.engine_qutip import QutipEngine
    from .engine_sim import SimEngine

    cls, tol = S.tolerance_class(spec), cfg["tolerances"]
    engines = {"E0": SimEngine(spec, cfg["max_step"][cls]), "R1": QutipEngine(spec), "R2": DilationEngine(spec)}
    results, seconds = {}, {}
    for k, e in engines.items():
        t0 = time.perf_counter()
        results[k] = e.run()
        seconds[k] = time.perf_counter() - t0
    cmp = C.compare_runs(results, cls, tol)
    d = int(np.prod(S.dims(spec)))
    out = {"name": spec["name"], "class": cls, "dim": d, "category": spec["category"], "seconds": seconds, "compare": cmp,
           "consistency": {k: C.branch_consistency(r) for k, r in results.items()}}
    lin = tol["linear"][cls]
    if "analytic" in spec:
        a = {k: analytic(spec, r) for k, r in results.items()}
        limit = {"linear": lin, "sqrt": float(np.sqrt(lin))}
        out["analytic"] = {"benchmark": spec["analytic"],
                           "engines": {k: {"max_diff": v[1], "tolerance": limit[v[0]]} for k, v in a.items()}}
    if "process" in spec:
        p0 = engines["E0"].process()
        p1, p2 = engines["R1"].process_outputs(), engines["R2"].process_outputs()
        ups2 = engines["R2"].process_tomography()
        gap = lambda x, y: float(max(np.max(np.abs(x[n] - y[n])) for n in x))       # noqa: E731
        out["process"] = {"E0 direct vs R1 direct": gap(p0["direct"], p1), "E0 direct vs R2 direct": gap(p0["direct"], p2),
                          "R1 direct vs R2 direct": gap(p1, p2), "E0 link product vs R1 direct": gap(p0["linked"], p1),
                          "E0 link product vs R2 direct": gap(p0["linked"], p2),
                          "E0 process tensor vs R2 tomography": float(np.max(np.abs(p0["upsilon"] - ups2)))}
        for k, v in (("E0", p0["direct"]), ("R1", p1), ("R2", p2)):
            results[k]["process_outputs"] = v
        results["E0"]["upsilon"], results["R2"]["upsilon"] = p0["upsilon"], ups2
    return {"summary": out, "results": results}


def compare_alice(spec: dict, ref_spec: dict, res: dict, ref: dict, limit: float) -> dict:
    """Bob's side of a variant against the reference variant (they differ only in Alice's actions)."""
    out = {}
    lab = {e["label"]: e["party"] for e in spec["events"] + ref_spec["events"]}
    for k in ENGINES:
        a, b = res[k], ref[k]
        d = max(C.trace_distance(x["reduced"]["B"], y["reduced"]["B"]) for x, y in zip(a["states"], b["states"]))
        joint = max(C.trace_distance(x["rho"], y["rho"]) for x, y in zip(a["states"], b["states"]))
        law = max(C.law_distance(C.party_law(x, lab, "B"), C.party_law(y, lab, "B")) for x, y in zip(a["states"], b["states"]))
        row = {"bob_state": d, "bob_outcome_law": law, "joint_state": joint}
        if "process_outputs" in a:
            row["bob_process_outputs"] = max(C.trace_distance(a["process_outputs"][n], b["process_outputs"][n])
                                             for n in a["process_outputs"])
        if "upsilon" in a:
            row["bob_process_tensor"] = C.trace_distance(a["upsilon"], b["upsilon"])
        out[k] = row
    return {"variant": spec["name"], "reference": ref_spec["name"], "expect": spec["ns"]["expect"],
            "category": spec["category"], "limit": limit, "engines": out}


# ---------------------------------------------------------------------- trajectories
def run_trajectories(job) -> dict:
    spec, e0_states, cfg, seed = job
    from ..qhkc_ref.engine_trajectories import TrajectoryEngine

    tc = cfg["trajectories"]
    t0 = time.perf_counter()
    est = TrajectoryEngine(spec, tc["n"], seed).estimate(spec["observe"]["reduced"])
    worst, bad, n_el, max_sem = 0.0, 0, 0, 0.0
    for s, ref in zip(est["states"], e0_states):
        for sub, x in s.items():
            for part, sem in ((np.real, x["sem_re"]), (np.imag, x["sem_im"])):
                diff = np.abs(part(x["mean"]) - part(ref[sub]))
                lim = tc["sigmas"] * sem + tc["floor"]
                worst = max(worst, float(np.max(diff / lim)))
                bad += int(np.sum(diff > lim))
                n_el += diff.size
                max_sem = max(max_sem, float(sem.max()))
    return {"name": spec["name"], "seed": seed, "n": tc["n"], "elements": n_el, "failures": bad, "max_ratio": worst,
            "max_standard_error": max_sem, "seconds": time.perf_counter() - t0}


# ---------------------------------------------------------------------- sensitivity (corrupted scenarios)
def mutations(specs: dict[str, dict]) -> list[tuple[str, str, dict]]:
    """(description, original name, corrupted spec): typical convention and modelling errors."""
    out = []

    def mut(name, desc, f):
        s = copy.deepcopy(specs[name])
        f(s)
        out.append((desc, name, s))

    def dagger_jump(s):
        s["dissipators"][1]["op"] = S.enc(S.dec(s["dissipators"][1]["op"]).conj().T)

    def rate(s):
        s["dissipators"][0]["coef"]["const"] *= 1.001

    def h_sign(s):
        s["hamiltonian"][2]["coef"]["const"] *= -1

    def order(s):
        a, b = s["events"][0], s["events"][1]
        a["time"], b["time"] = b["time"], a["time"]
        s["events"].sort(key=lambda e: e["time"])

    def tensor_order(s):
        m = S.dec(s["initial"]["data"]).reshape(2, 2)
        s["initial"]["data"] = S.enc(m.T.reshape(-1))

    def conj(s):
        for br in s["events"][0]["branches"]:
            for i, k in enumerate(br):
                br[i] = S.enc(S.dec(k).conj())

    def cutoff(s):
        keep = [0, 1]
        dims = S.dims(s)
        s["subsystems"][3][1] = 2
        s["initial"]["data"] = S.enc(S.dec(s["initial"]["data"]).reshape(dims)[..., keep].reshape(-1))
        for t in s["hamiltonian"] + s["dissipators"]:
            if "MB" in t["on"]:
                d = S.dec(t["op"]).shape[0]
                idx = [i for i in range(d) if i % 3 in keep]
                t["op"] = S.enc(S.dec(t["op"])[np.ix_(idx, idx)])

    mut("S10_amplitude_damping/both_fields", "lowering operator of B replaced by its adjoint", dagger_jump)
    mut("S08_depolarization/B_markov", "one GKSL rate wrong by 0.1 %", rate)
    mut("S02_alice_measurement/Z", "sign of Bob's Z field", h_sign)
    mut("S05_sequential/full", "two measurements swapped in time", order)
    mut("S09_decoherence/dephasing", "tensor factors of the initial state swapped", tensor_order)
    mut("S02_alice_measurement/Y", "measurement operators complex-conjugated", conj)
    mut("S12_local_environment/pm_idle", "Bob's mode truncated at one excitation instead of two", cutoff)
    return out


def run_mutation(job) -> dict:
    desc, name, original, bad, cfg = job
    from ..qhkc_ref.engine_dilation import DilationEngine
    from .engine_sim import SimEngine

    cls, tol = S.tolerance_class(original), cfg["tolerances"]
    a, b = SimEngine(original, cfg["max_step"][cls]).run(), DilationEngine(S.validate(bad)).run()
    worst, n = 0.0, 0
    for x, y in zip(a["states"], b["states"]):
        # the full comparison of the study; a corrupted model in another space has no comparable full state (inf)
        for q, kind, diff, tl in C.compare_states(x, y, cls, tol):
            if np.isfinite(diff) and diff > tl:
                n += 1
                worst = max(worst, diff / tl)
    return {"mutation": desc, "scenario": name, "flagged_quantities": n, "max_ratio": worst, "detected": n > 0}


# ---------------------------------------------------------------------- driver
def _commit() -> str:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_study(cfg: dict, workers: int = 4, only: str | None = None) -> tuple[dict, dict]:
    sd = cfg["seeds"]
    for s in [sd["process_probes"], *sd["trajectories"], sd["mutation_trajectories"]]:
        check_seed(s)
    t0 = time.perf_counter()
    specs = {s["name"]: s for s in build_all(cfg["scenarios"], sd["process_probes"])}
    if only:
        specs = {k: v for k, v in specs.items() if k.startswith(only)}
    with ProcessPoolExecutor(workers) as ex:
        done = dict(zip(specs, ex.map(run_scenario, [(s, cfg) for s in specs.values()])))
        lin = cfg["tolerances"]["linear"]
        alice = []
        for name, s in specs.items():
            if "ns" in s:
                ref = f"{s['group']}/{s['ns']['reference']}"
                cls = max((done[name]["summary"]["class"], done[ref]["summary"]["class"]), key=lin.get)
                alice.append(compare_alice(s, specs[ref], done[name]["results"], done[ref]["results"], lin[cls]))
        names = [n for n in cfg["trajectories"]["scenarios"] if n in specs]
        jobs = [(specs[n], [st["reduced"] for st in done[n]["results"]["E0"]["states"]], cfg, seed)
                for n, seed in zip(names, sd["trajectories"])]
        traj = list(ex.map(run_trajectories, jobs))
        muts = [] if only else list(ex.map(run_mutation, [(d, n, specs[n], b, cfg) for d, n, b in mutations(specs)]))
    res = {"study": cfg["study"], "commit": _commit(), "python": platform.python_version(), "config": cfg,
           "scenarios": {k: v["summary"] for k, v in done.items()}, "alice": alice, "trajectories": traj,
           "mutations": muts, "seconds": time.perf_counter() - t0}
    res["verdict"] = evaluate(res, cfg)
    return res, {"specs": specs, "results": {k: v["results"] for k, v in done.items()}}


def evaluate(res: dict, cfg: dict) -> dict:
    sc = res["scenarios"].values()
    lin = cfg["tolerances"]["linear"]
    ok = {"B1": all(not s["compare"]["failures"] for s in sc),
          "B2": all(v <= lin[s["class"]] for s in sc for v in s["consistency"].values()),
          "B3": all(e["max_diff"] <= e["tolerance"] for s in sc if "analytic" in s for e in s["analytic"]["engines"].values()),
          "B4": all(v <= lin["ode"] for s in sc if "process" in s for v in s["process"].values())}
    b5 = []
    for a in res["alice"]:
        for row in a["engines"].values():
            if a["expect"] == "equal":
                b5.append(all(v <= a["limit"] for q, v in row.items() if q != "joint_state"))
            else:
                b5.append(row["bob_state"] >= cfg["differ_min"])
    ok["B5"] = all(b5)
    ok["B6"] = all(t["failures"] == 0 for t in res["trajectories"])
    ok["B7"] = all(m["detected"] for m in res["mutations"])
    return ok


def report(res: dict) -> str:
    e = lambda x: f"{x:.1e}"                                                              # noqa: E731
    pairs = ["E0 vs R1", "E0 vs R2", "R1 vs R2"]
    L = ["# QHKC-sim v3, этап B: таблицы прогона", "", f"Коммит `{res['commit']}`, {res['seconds']:.0f} с. "
         "E0 — `qhkc_sim`, R1 — QuTiP, R2 — собственный движок (очищения, дилатация, ОДУ).", "", "## Предсказания", "",
         "| | Предсказание | Итог |", "|---|---|---|"]
    L += [f"| {k} | {res['config']['predictions'][k]} | {'выполнено' if v else '**НЕ выполнено**'} |"
          for k, v in res["verdict"].items()]
    L += ["", "## Согласие движков (наибольшая разность линейных величин; отношение к допуску по всем величинам)", "",
          "| Сценарий | кат. | D | класс | " + " | ".join(pairs) + " | худшее отношение | отказов |",
          "|---|---|---|---|---|---|---|---|---|"]
    nonlin = {"concurrence", "chsh", "mi", "conditional states"}
    for n, s in res["scenarios"].items():
        fam = s["compare"]["families"]
        cells = [e(max(v["max_diff"] for f, v in fam[p].items() if f not in nonlin)) for p in pairs]
        ratio = max(v["max_ratio"] for p in pairs for v in fam[p].values())
        L.append(f"| {n} | {s['category']} | {s['dim']} | {s['class']} | " + " | ".join(cells)
                 + f" | {ratio:.1e} | {len(s['compare']['failures'])} |")
    L += ["", "## По видам величин (максимум по всем сценариям)", "", "| Величина | " + " | ".join(pairs) + " |", "|---|---|---|---|"]
    fams = sorted({f for s in res["scenarios"].values() for p in pairs for f in s["compare"]["families"][p]})
    for f in fams:
        L.append(f"| {f} | " + " | ".join(e(max(s["compare"]["families"][p].get(f, {"max_diff": 0})["max_diff"]
                                                for s in res["scenarios"].values())) for p in pairs) + " |")
    L += ["", "## Аналитические эталоны (max |движок − формула|)", "", "| Сценарий | Эталон | E0 | R1 | R2 | допуск |", "|---|---|---|---|---|---|"]
    for n, s in res["scenarios"].items():
        if "analytic" in s:
            a = s["analytic"]
            L.append(f"| {n} | {a['benchmark']} | " + " | ".join(e(a["engines"][k]["max_diff"]) for k in ENGINES)
                     + f" | {e(a['engines']['E0']['tolerance'])} |")
    L += ["", "## Многовременной процесс Боба", "", "| Сравнение | max по вариантам S14 |", "|---|---|"]
    proc = [s["process"] for s in res["scenarios"].values() if "process" in s]
    if proc:
        L += [f"| {k} | {e(max(p[k] for p in proc))} |" for k in proc[0]]
    L += ["", "## Сторона Боба: вариант против эталона, отличающегося только действиями Алисы", "",
          "Наибольшее расстояние по времени. «Совместное» — изменение полного состояния (не сигнал).", "",
          "| Вариант | кат. | ожидание | ρ_B: E0 | R1 | R2 | закон исходов Боба (max) | процесс Боба (max) | совместное (E0) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for a in res["alice"]:
        r = a["engines"]
        pr = [v[q] for v in r.values() for q in ("bob_process_outputs", "bob_process_tensor") if q in v]
        L.append(f"| {a['variant']} | {a['category']} | {a['expect']} | " + " | ".join(e(r[k]["bob_state"]) for k in ENGINES)
                 + f" | {e(max(v['bob_outcome_law'] for v in r.values()))} | {e(max(pr)) if pr else '—'} | {e(r['E0']['joint_state'])} |")
    L += ["", "## Квантовые траектории против E0", "", "| Сценарий | seed | N | элементов | вне допуска | худшее отношение | max ст. ошибка |",
          "|---|---|---|---|---|---|---|"]
    L += [f"| {t['name']} | {t['seed']} | {t['n']} | {t['elements']} | {t['failures']} | {t['max_ratio']:.2f} | {e(t['max_standard_error'])} |"
          for t in res["trajectories"]]
    L += ["", "## Чувствительность сравнения: намеренные ошибки", "", "| Ошибка | Сценарий | Отмечено величин | Худшее отношение к допуску |", "|---|---|---|---|"]
    L += [f"| {m['mutation']} | {m['scenario']} | {m['flagged_quantities']} | {e(m['max_ratio'])} |" for m in res["mutations"]]
    return "\n".join(L) + "\n"


def write(out: Path, res: dict, data: dict) -> None:
    out.mkdir(parents=True)
    (out / "stage_b_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "stage_b_report.md").write_text(report(res), encoding="utf-8")
    (out / "specs").mkdir()
    for name, s in data["specs"].items():
        (out / "specs" / f"{name.replace('/', '__')}.json").write_text(json.dumps(s, sort_keys=True), encoding="utf-8")
    arrays = {}
    for name, r in data["results"].items():
        for k in ENGINES:
            arrays[f"{name}/{k}/rho"] = np.array([s["rho"] for s in r[k]["states"]])
            for q in ("process_outputs", "upsilon"):
                if q in r[k]:
                    v = r[k][q]
                    arrays[f"{name}/{k}/{q}"] = np.array([v[n] for n in sorted(v)]) if isinstance(v, dict) else v
    np.savez_compressed(out / "stage_b_states.npz", **arrays)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", help="development only: run the scenarios whose name starts with this prefix")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    res, data = run_study(cfg, a.workers, a.only)
    write(out, res, data)
    print(json.dumps(res["verdict"]), f"{res['seconds']:.0f} s")


if __name__ == "__main__":
    main()
