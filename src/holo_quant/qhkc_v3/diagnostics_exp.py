"""POST HOC diagnostics of the experimental comparison (written after its registered run; no verdict is changed).

    PYTHONPATH=src python -m holo_quant.qhkc_v3.diagnostics_exp > reports/QHKC_sim_v3/stage_c_exp/diagnostics_posthoc.txt
"""
from __future__ import annotations

from . import common                                   # first: limits BLAS threads

import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import exp_data, stage_c_exp as s

RES = Path("reports/QHKC_sim_v3/stage_c_exp/results.json")
DRAWS = 40


def task(job):
    cfg, name, run, lab = job
    c = cfg["tomo"]
    rng = np.random.default_rng([cfg["seeds"]["tomo"], sorted(c["seed_order"]).index(f"{name} {run}")])
    n = exp_data.relabel(lab)
    order = rng.permutation(324)
    mask = np.zeros(324, bool)
    mask[order[:162]] = True
    t = tuple(float(x) for x in run.split(","))
    v, _ = s.fit("markov", n, mask.reshape(6, 3, 6, 3), t, c["devices"][name], rng, c["starts"]["markov"])   # same fit as in the run
    law = np.clip(s.model_law("markov", v, t), 1e-12, None)
    shots, phi = int(n[0, 0, 0, 0].sum()), max(s.noise_level(n), 1.0)
    conc = (shots - phi) / (phi - 1) if phi > 1.0001 else None                  # Dirichlet-multinomial with variance x phi
    rng = np.random.default_rng([cfg["seeds"]["tomo"], 99])
    d = []
    for _ in range(DRAWS):
        p = law.reshape(-1, 4)
        if conc:
            p = np.stack([rng.dirichlet(conc * q) for q in p])
        k = exp_data.relabel(rng.multinomial(shots, p / p.sum(1, keepdims=True)).reshape(n.shape))
        d.append(s.metrics(s.nearest_process(s.process_matrix(k / k.sum((-1, -2), keepdims=True)), tol=1e-7)))
    ns = [x["negativity"] for x in d]
    d = [x["D"] for x in d]
    zz = lab.sum(-1)[4:, 2].sum((1, 2)).astype(float)                           # preparations z+-, basis z at B
    return f"{name} {run}", phi, s.published_metric(law), np.mean(d), np.quantile(d, [0.025, 0.975]), np.quantile(ns, [0.025, 0.975]), zz[0, 1] / zz[0].sum(), zz[1, 0] / zz[1].sum()


if __name__ == "__main__":
    r = json.loads(RES.read_text(encoding="utf-8"))
    cfg, tomo = r["config"], r["tomo"]["sets"]
    print("POST HOC. Commit", common.commit())
    print("\n1. Units and signs of the published metrics (X4 compared bits with nats)")
    print("   max |D ln2 - D_published|        =", f"{max(abs(x['metrics']['D'] * math.log(2) - x['published']['D']) for x in tomo.values()):.1e}")
    print("   max ||N| - |N_published||        =", f"{max(abs(abs(x['metrics']['negativity']) - abs(x['published']['negativity'])) for x in tomo.values()):.1e}")
    print("\n2. D in bits: data; best memoryless model with infinitely many shots; with shot noise and the measured drift [95 %]; the same for the negativity;")
    print("   wrong outcomes at B for z preparations read in the z basis (1|0, 0|1)")
    jobs = [(cfg, name, run, n) for name in ("ibm", "uq") for run, n in
            exp_data.tomography_counts(cfg["data"], cfg["tomo"]["devices"][name]["file"], cfg["sha256"]).items()]
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        for k, phi, inf, mean, q, qn, e10, e01 in ex.map(task, jobs):
            print(f"   {k:20s} data {tomo[k]['metrics']['D']:.3f}   infinite shots {inf:.3f}   with noise and drift x{phi:.2f}: {mean:.3f} [{q[0]:.3f}; {q[1]:.3f}]   negativity data {tomo[k]['metrics']['negativity']:.4f}, model [{qn[0]:.4f}; {qn[1]:.4f}]   errors at B {e10:.4f}, {e01:.4f}")
    print("\n3. Bell tests: pooled dependence of one side on the other side's setting, all recorded events")
    for k, x in r["bell"]["runs"].items():
        for who, b in x["pooled_bounds"].items():
            print(f"   {k}, {who}: {b['mean']:+.4f} +- {b['sigma']:.4f}")
    for who in ("B given a", "A given b"):
        b = [x["pooled_bounds"][who] for x in r["bell"]["runs"].values()]
        w = np.array([1 / x["sigma"] ** 2 for x in b])
        m, sd = float(w @ [x["mean"] for x in b] / w.sum()), float(w.sum() ** -0.5)
        print(f"   both runs, {who}: {m:+.4f} +- {sd:.4f}; 95 % interval [{m - 1.96 * sd:+.4f}; {m + 1.96 * sd:+.4f}]")
    print("\n4. Phase qubits: rms deviation per tomography setting")
    u = r["ucsb"]["probabilities"]
    d = np.array(u["data"])
    for k in ("markov", "quasistatic", "no decoherence"):
        print(f"   {k:16s}", "  ".join(f"{a} {math.sqrt(np.mean((np.array(p) - q)[1:] ** 2)):.3f}" for a, p, q in zip(r["ucsb"]["settings"], u[k], d)))
    print("   unrounded rms:", ", ".join(f"{k} {v['rms']:.5f}" for k, v in r["ucsb"]["models"].items()))
