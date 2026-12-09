"""Audit of QHKC-sim v2 stages S3, S4, S6 (2026-12; exploratory).

    python -m holo_quant.qhkc_sim.studies.audit --config configs/qhkc_sim_audit.json
        --out reports/QHKC_sim_audit

Question of the project: can information about Alice's action become available to Bob ONLY
through the physical system of entangled particles, without any additional channel? The audit
checks every model and scenario for channels and leaks that would answer this question by
construction, and reruns what was affected. Old results are never modified.

AU1  inventory: physical connections of every S3 / S6 scenario family (from the dynamics, not from
     labels) and declared channels of every S4 model -> category 1 / 2 / 3 (``categories``)
AU2  physicality: instruments CPTP, GKSL rates, states Hermitian / PSD / trace 1 along trajectories
AU3  Toner-Bacon taint: Bob's outputs with identical randomness for different Alice axes, with and
     without the classical bit
AU4  sampler taint: Bob's records for symbol 0 vs 1 with identical randomness, old (joint_v1) and
     new (bob_first) sampler
AU5  seed oracle on the EXISTING S6 v1 packages: what a Bob-side read plus public code can recover
AU6  S6 rerun: export v2 (public / hidden metadata, opaque names), bob_first sampler, Vectron + MF
AU7  S3 E6 rerun with the bob_first sampler (MF, KH)
AU8  S4 reclassified: decomposition dependence of the branchwise nonlinear rule, category-1 models,
     where every non-zero signal comes from, Bell violation vs signalling
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

from ..bridge import BASES, auc_summary, holm, key_protocol, keyed_series
from ..categories import ENTANGLEMENT_ONLY, EXPLICIT_CHANNEL, NAMES, category_of
from ..channels import Channel as QChannel
from ..correlations import trace_distance
from ..environment import pseudomode, shared_mode, thermal_relaxation
from ..evolution import Scenario, average
from ..interaction import Protocol, exchange
from ..measurement import pauli_measurement
from ..models import StandardQM
from ..models.collapse import CollapseModel
from ..models.gpt import pr_box, quantum_box, signalling_box, tsirelson_settings, white_noise
from ..models.hidden_variable import TonerBacon
from ..models.nonlinear import NonlinearQM
from ..sampling import chi2_gof, stream
from ..states import bell
from . import s3_alice_bob as s3
from . import s4_models as s4
from . import s6_vectron as s6

ROOT = s3.ROOT


def load_config(path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for s in cfg["seeds"] + cfg["seeds_s6_rerun"] + cfg["seeds_e6_rerun"]:
        if s in s3.RESERVED_SEEDS or not 5101 <= s <= 5199:
            raise ValueError(f"seed {s} is outside the QHKC exploratory range 5101-5199")
    cfg["_s3"] = s3.load_config(ROOT / cfg["s3_config"])
    cfg["_s4"] = s4.load_config(ROOT / cfg["s4_config"])
    cfg["_s6"] = s6.load_config(ROOT / cfg["s6_config"])
    return cfg


# =========================================================================== scenario families
def s3_scenarios(c3: dict) -> dict[str, tuple[Scenario, int]]:
    """Every scenario family built by the S3 runner (same builders, same parameters) with the
    category expected from its construction (2 iff a coupling or a shared mode is present)."""
    ps, bs = s3.pair_state, s3.base_scenario
    phi = ps(c3, "phi_plus")
    pm, e5 = c3["e4"]["pseudomode"], c3["e5"]
    out: dict[str, tuple[Scenario, int]] = {}
    for setting in ("ideal", "noisy"):
        for sname in c3["states"]:
            out[f"E1/{sname}/{setting}"] = (bs(c3, ps(c3, sname), setting), 1)
    out["E2/ideal_no_modes"] = (bs(c3, phi, "ideal", modes=()), 1)
    out["E2/noisy_no_modes"] = (bs(c3, phi, "noisy", modes=()), 1)
    out["E3/partial_noisy_MA_MB"] = (bs(c3, ps(c3, "partial"), "noisy", modes=("MA", "MB")), 1)
    out["E4a/pseudomode"] = (Scenario(s3.with_modes(phi, ("MA",)), protocols=[Protocol("A", ("A", "MA")), Protocol("B", ("B",))],
                                      environments=[pseudomode("A", "MA", pm["gamma0"], pm["lam"])]), 1)
    out["E4a/markov"] = (Scenario(phi, protocols=[Protocol("A", ("A",)), Protocol("B", ("B",))],
                                  dissipators=thermal_relaxation("A", 1.0 / pm["gamma0"])), 1)
    bob_env = pseudomode("B", "MB", pm["gamma0"], pm["lam"])
    out["E4b/separate"] = (bs(c3, phi, "noisy", modes=("MA", "MB"), environments=[bob_env]), 1)
    out["E4b/exchange_xy"] = (bs(c3, phi, "noisy", modes=("MA", "MB"), environments=[bob_env],
                                 couplings=[exchange(c3["e4"]["exchange_j"], "A", "B", "xy")]), 2)
    out["E4b/shared_mode"] = (bs(c3, phi, "noisy", modes=("MA", "MB", "MS"),
                                 environments=[bob_env, shared_mode("MS", ("A", "B"), c3["e4"]["shared_mode"]["g"],
                                                                    c3["e4"]["shared_mode"]["kappa"])]), 2)
    out["E4d/backflow"] = (Scenario(s3.with_modes(phi, ("MA",)), protocols=[Protocol("A", ("A", "MA")), Protocol("B", ("B",))],
                                    environments=[pseudomode("A", "MA", pm["gamma0"], pm["lam"])],
                                    dissipators=thermal_relaxation("B", c3["noise"]["B"]["t1"], c3["noise"]["B"]["t2"])), 1)
    from ..analysis import product_of_marginals

    for key, init in (("marginals_of_partial", product_of_marginals(ps(c3, "partial"))),
                      ("marginals_of_werner", product_of_marginals(ps(c3, "werner"))),
                      ("generic_pure_product", s3.generic_product(c3))):
        out[f"E5a/{key}"] = (bs(c3, init, "noisy"), 1)
    out["E5b/mirror"] = (bs(c3, s3.generic_product(c3), "ideal", modes=("MA", "MB")), 1)
    for kind in ("zz", "xy", "heisenberg", "shared_mode"):
        for sname, init in (("phi_plus", phi), ("generic_product", s3.generic_product(c3))):
            if kind == "shared_mode":
                sc = bs(c3, init, "noisy", modes=("MA", "MS"),
                        environments=[shared_mode("MS", ("A", "B"), e5["shared_mode"]["g"], e5["shared_mode"]["kappa"])])
            else:
                sc = bs(c3, init, "noisy", couplings=[exchange(e5["exchange_j"], "A", "B", kind)])
            out[f"E5c/{kind}/{sname}"] = (sc, 2)
    out["E5d/numerics"] = (bs(c3, phi, "noisy"), 1)
    for sname in c3["e6"]["states"]:
        for cname, cond in c3["e6"]["conditions"].items():
            couplings = [exchange(e5["exchange_j"], "A", "B", cond["coupling"])] if "coupling" in cond else []
            out[f"E6/{sname}/{cname}"] = (bs(c3, ps(c3, sname), "noisy", couplings=couplings), 2 if couplings else 1)
    return out


def s6_scenarios(cfg6: dict) -> dict[str, tuple[Scenario, int]]:
    return {f"S6/{s6._cond_name(c)}": (s6.slot_laws(cfg6, c)[1], 2 if "coupling" in c else 1) for c in cfg6["conditions"]}


# =========================================================================== AU1
def au1(cfg: dict) -> dict:
    rows = []
    fam = s3_scenarios(cfg["_s3"]) | s6_scenarios(cfg["_s6"])
    for name, (sc, expected) in fam.items():
        ne = sc.nonlocal_elements()
        rows.append({"scenario": name, "expected_category": expected, "category": category_of(sc.channels()),
                     "nonlocal_elements": ne, "unlabelled": [e for e in ne if e.startswith("unlabelled:")],
                     "connections": sc.party_connections(),
                     "channels": [c.describe() for c in sc.channels()]})
    c4 = cfg["_s4"]
    models = {k: (m.category, [c.describe() for c in m.channels], m.premises) for k, m in s4.state_models(c4).items()}
    for comm in (True, False):
        tb = TonerBacon(0.6, communicate=comm)
        models[f"toner_bacon({'bit' if comm else 'bit cut'})"] = (tb.category, [c.describe() for c in tb.channels], tb.premises)
    rho = bell().matrix
    for key, box in (("pr_box", pr_box()), ("white_noise", white_noise()), ("signalling_box", signalling_box(1.0)),
                     ("quantum_box", quantum_box(rho, *tsirelson_settings()))):
        models[key] = (category_of(box.channels), [c.describe() for c in box.channels], box.premises)
    expected_models = {"standard": 1, "collapse": 1, "nonlinear_reduced": 1, "nonlinear_branchwise": 3,
                       "toner_bacon(bit)": 3, "toner_bacon(bit cut)": 1, "pr_box": 1, "white_noise": 1,
                       "signalling_box": 3, "quantum_box": 1}
    coll = CollapseModel({"A": c4["collapse"]["gamma"], "B": c4["collapse"]["gamma"]}).scenario(s4._pair_scenario())
    return {"scenarios": rows,
            "models": {k: {"category": v[0], "expected_category": expected_models[k], "channels": v[1],
                           "premises": list(v[2])} for k, v in models.items()},
            "collapse_multi_subsystem_terms": coll.physical_links(),
            "collapse_party_connections": coll.party_connections()}


# =========================================================================== AU2
def _instrument_checks(acts: dict) -> list[dict]:
    rows = []
    for name, prot in acts.items():
        for op in prot.events():
            inst = op.instrument()
            comp = float(np.max(np.abs(sum(inst.effects()) - np.eye(inst.d_in))))
            cp = min(float(np.min(np.linalg.eigvalsh(b.choi()))) for b in inst.branches)
            rows.append({"action": name, "operation": op.label, "outcomes": inst.n_outcomes,
                         "completeness_error": comp, "choi_min_eig": cp})
    return rows


def _state_checks(tree_by_time) -> dict:
    worst = {"prob_sum_error": 0.0, "trace_error": 0.0, "hermiticity_error": 0.0, "min_eig": 1.0}
    for branches in tree_by_time:
        worst["prob_sum_error"] = max(worst["prob_sum_error"], abs(sum(b.probability for b in branches) - 1))
        for b in branches:
            m = b.state.matrix
            worst["trace_error"] = max(worst["trace_error"], abs(np.trace(m).real - 1))
            worst["hermiticity_error"] = max(worst["hermiticity_error"], float(np.max(np.abs(m - m.conj().T))))
            worst["min_eig"] = min(worst["min_eig"], float(np.min(np.linalg.eigvalsh(0.5 * (m + m.conj().T)))))
    return worst


def au2(cfg: dict) -> dict:
    c3, c4 = cfg["_s3"], cfg["_s4"]
    acts = s3.alice_actions(c3)
    inst = _instrument_checks(acts)
    rates = []
    for name, (sc, _) in s3_scenarios(c3).items():
        for prot in acts.values():
            if set(prot.subsystems) <= set(sc.space.names) and prot.subsystems == sc.protocols[0].subsystems:
                lind = sc.with_protocol(prot).lindbladian()
                rates.extend(float(g) for g, _ in lind.jumps(0.75))
    worst_e1, per = None, {}
    for setting in ("ideal", "noisy"):
        for sname in c3["states"]:
            sc = s3.base_scenario(c3, s3.pair_state(c3, sname), setting)
            for n, prot in acts.items():
                w = _state_checks(StandardQM().branches(sc.with_protocol(prot), c3["times"], max_step=c3["max_step"]))
                per[f"standard/{sname}/{setting}/{n}"] = w
    scen = s3.base_scenario(c3, bell(), "ideal")
    for key, model in s4.state_models(c4).items():
        if key == "standard":
            continue
        for n in c4["alice_bob"]["actions"]:
            w = _state_checks(model.branches(scen.with_protocol(acts[n]), c4["alice_bob"]["times"], max_step=c4["max_step"]))
            per[f"{key}/phi_plus/ideal/{n}"] = w
    worst_e1 = {k: (max if k != "min_eig" else min)(v[k] for v in per.values()) for k in
                ("prob_sum_error", "trace_error", "hermiticity_error", "min_eig")}
    return {"instruments": inst, "max_completeness_error": max(r["completeness_error"] for r in inst),
            "min_choi_eig": min(r["choi_min_eig"] for r in inst), "min_gksl_rate": min(rates) if rates else 0.0,
            "n_trajectories": len(per), "worst": worst_e1}


# =========================================================================== AU3
def au3(cfg: dict) -> dict:
    c = cfg["toner_bacon"]
    seeds = cfg["seeds"][:5]
    n_tot = c["n_per_seed"] * len(seeds)
    out = {"n": n_tot, "by_delta": {}}
    for delta in c["deltas"]:
        row = {}
        for comm in (True, False):
            tb = TonerBacon(delta, communicate=comm)
            mean_b = np.zeros((len(c["alice_axes"]), len(c["bob_axes"])))
            identical = True
            for j, b in enumerate(c["bob_axes"]):
                ref = None
                for i, a in enumerate(c["alice_axes"]):
                    bs = np.concatenate([tb.outcomes(a, b, c["n_per_seed"], stream(s, "AU3", delta, j))[1] for s in seeds])
                    mean_b[i, j] = bs.mean()
                    if ref is None:
                        ref = bs
                    elif not np.array_equal(ref, bs):
                        identical = False
            box, se = tb.box(*tsirelson_settings(), c["n_per_seed"], stream(seeds[0], "AU3", "box", delta, comm))
            row["bit" if comm else "bit_cut"] = {
                "bob_outputs_identical_across_alice_axes": identical,
                "max_signalling": float(np.max(mean_b.max(axis=0) - mean_b.min(axis=0))),
                "bob_mean": mean_b.round(6).tolist(), "chsh": box.chsh(), "chsh_se_bound": 6 * 4 * se * 2,
                "category": tb.category}
        row["se_difference"] = math.sqrt(2.0 / n_tot)
        out["by_delta"][f"{delta:g}"] = row
    return out


# =========================================================================== AU4
def _all_conditions(cfg: dict) -> dict:
    """{name: (laws, positive_control, alice_records)} for S3-E6 and S6 conditions."""
    c3 = cfg["_s3"]
    acts = s3.alice_actions(c3)
    out = {}
    for sname in c3["e6"]["states"]:
        for cname, cond in c3["e6"]["conditions"].items():
            couplings = [exchange(c3["e5"]["exchange_j"], "A", "B", cond["coupling"])] if "coupling" in cond else []
            sc = s3.base_scenario(c3, s3.pair_state(c3, sname), "noisy", couplings=couplings)
            laws = {k: s3._slot_laws(c3, sc, acts[cond[k]], c3["e6"]["t_bob"]) for k in ("plus", "minus")}
            out[f"E6/{sname}/{cname}"] = (laws, bool(couplings), _has_records(laws))
    for cond in cfg["_s6"]["conditions"]:
        laws = s6.slot_laws(cfg["_s6"], cond)[0]
        out[f"S6/{s6._cond_name(cond)}"] = (laws, "coupling" in cond, _has_records(laws))
    return out


def _has_records(laws) -> bool:
    return any(len(r[0]) > 0 for k in ("plus", "minus") for law in laws[k] for r in law.records)


def au4(cfg: dict) -> dict:
    c3 = cfg["_s3"]
    e6 = c3["e6"]
    keys = key_protocol(c3["key_seed"], e6["key_length"], e6["n_slots"]).keys
    n_series = cfg["sampler_taint"]["n_series"]
    seed = cfg["seeds"][0]
    out = {}
    for name, (laws, positive, records) in _all_conditions(cfg).items():
        row = {"positive_control": positive, "alice_records": records,
               "exact_bob_tv": max(abs(laws["plus"][b].bob_plus() - laws["minus"][b].bob_plus()) for b in range(3))}
        for sampler in ("bob_first", "joint_v1"):
            gens = [(stream(seed, "AU4", name, "bob"), stream(seed, "AU4", name, "src")) for _ in (0, 1)]
            diff = 0
            counts = {(k, b): np.zeros(len(laws[k][b].p)) for k in ("plus", "minus") for b in range(3)}
            for _ in range(n_series):
                v0, a0 = keyed_series(laws, keys, 0, e6["n_slots"], *gens[0], sampler=sampler)
                v1, a1 = keyed_series(laws, keys, 1, e6["n_slots"], *gens[1], sampler=sampler)
                diff += int(np.sum(v0.outcome != v1.outcome))
                for aud in (a0, a1):
                    for k in ("plus", "minus"):
                        for b in range(3):
                            m = (aud["action"] == k) & (aud["basis"] == b)
                            counts[(k, b)] += np.bincount(aud["index"][m], minlength=len(laws[k][b].p))
            gof = [chi2_gof(counts[(k, b)], laws[k][b].p)["p"] for k in ("plus", "minus") for b in range(3)]
            row[sampler] = {"differing_slots": diff, "slots_compared": n_series * e6["n_slots"], "gof_p": gof}
        out[name] = row
    p_all = [p for r in out.values() for p in r["bob_first"]["gof_p"]]
    return {"conditions": out, "bob_first_gof_min_holm_p": float(np.min(holm(p_all)))}


# =========================================================================== AU5 (seed oracle)
def _replay_scores(laws, keys, n_slots, seed, name, outcome, basis, sampler, tags=("bob", "source")):
    """For each series in stream order: Bob's outcome series predicted under symbol 0 and 1 from the
    regenerated streams; score = (matches under 1) - (matches under 0); also checks the basis replay."""
    rb, rs = stream(seed, tags[0], name), stream(seed, tags[1], name)
    scores, basis_ok = [], True
    for j in range(outcome.shape[0]):
        pred = {}
        for y in (0, 1):
            v, _ = keyed_series(laws, keys, y, n_slots, copy.deepcopy(rb), copy.deepcopy(rs), sampler=sampler)
            pred[y] = v
        basis_ok &= bool(np.array_equal(pred[0].basis, basis[j]))
        keyed_series(laws, keys, 0, n_slots, rb, rs, sampler=sampler)           # advance both streams
        scores.append(float(np.mean(outcome[j] == pred[1].outcome) - np.mean(outcome[j] == pred[0].outcome)))
    return np.array(scores), basis_ok


def au5(cfg: dict) -> dict:
    from ..export import read_package

    cfg6 = cfg["_s6"]
    e6 = cfg6["_catalog"]["e6"]
    keys = key_protocol(cfg6["_catalog"]["key_seed"], e6["key_length"], e6["n_slots"]).keys
    pdir = ROOT / cfg["old_s6_packages"]
    laws_cache: dict = {}
    per: dict = {}
    for js in sorted(pdir.glob("*.json")):
        read = read_package(js, groups=("bob",))                       # Bob-side read: arrays + returned manifest
        meta = read["manifest"].get("meta", {})
        if meta.get("kind") != "keyed_pair_stream":
            continue
        bob = read["arrays"]
        seed, cond = meta["seed"], meta["condition"]                    # visible to the Bob-side read in format v1
        name = s6._cond_name(cond)
        if name not in laws_cache:
            laws_cache[name] = s6.slot_laws(cfg6, cond)[0]              # public code + public config
        n_series = bob["bob/outcome"].shape[0]
        guess = stream(seed, "order", name).permutation(np.repeat([0, 1], n_series // 2))
        scores, basis_ok = _replay_scores(laws_cache[name], keys, e6["n_slots"], seed, name, bob["bob/outcome"],
                                          bob["bob/basis"], "joint_v1")
        truth = read_package(js, groups=("truth",))["arrays"]["truth/symbol"].astype(int)   # only for evaluation
        d = per.setdefault(name, {"condition": cond, "scores": [], "y": [], "order_exact": [], "basis_replay": [],
                                  "legacy_meta_not_separated": read["manifest"].get("legacy_meta_not_separated", False),
                                  "alice_records": _has_records(laws_cache[name])})
        d["scores"].extend(scores.tolist())
        d["y"].extend(truth.tolist())
        d["order_exact"].append(bool(np.array_equal(guess, truth)))
        d["basis_replay"].append(basis_ok)
    out = {}
    for name, d in per.items():
        out[name] = {"condition": d["condition"], "alice_records": d["alice_records"],
                     "positive_control": bool(d["condition"].get("positive_control")),
                     "truth_from_seed_exact_packages": sum(d["order_exact"]), "packages": len(d["order_exact"]),
                     "basis_replay_exact": all(d["basis_replay"]), "key_attack": auc_summary(np.array(d["scores"]), np.array(d["y"])),
                     "legacy_meta_not_separated": d["legacy_meta_not_separated"]}
    return {"conditions": out}


# =========================================================================== AU6 (S6 rerun, export v2)
def au6(cfg: dict, out_dir: Path) -> dict:
    from ..export import make_package, read_package, write_package

    cfg6 = cfg["_s6"]
    cat = cfg6["_catalog"]
    e6 = cat["e6"]
    protocol = key_protocol(cat["key_seed"], e6["key_length"], e6["n_slots"])
    n = cfg6["n_series_per_symbol"]
    seeds = cfg["seeds_s6_rerun"]
    jobs = [(c, s) for c in cfg6["conditions"] for s in seeds]
    order = stream(seeds[0], "AU6", "package_order").permutation(len(jobs))
    before, paths = {}, []
    for pkg_no, j in enumerate(order):
        cond, seed = jobs[j]
        name = s6._cond_name(cond)
        laws, scen = s6.slot_laws(cfg6, cond)
        before[name] = s6.laws_fingerprint(laws)
        symbols = stream(seed, "order", "AU6", name).permutation(np.repeat([0, 1], n))
        rb, rs = stream(seed, "bob", "AU6", name), stream(seed, "source", "AU6", name)
        slot, basis, outcome, action, index = [], [], [], [], []
        for y in symbols:
            v, aud = keyed_series(laws, protocol.keys, int(y), e6["n_slots"], rb, rs, sampler="bob_first")
            slot.append(v.slot)
            basis.append(v.basis)
            outcome.append(v.outcome)
            action.append((aud["action"] == "plus").astype(np.uint8))
            index.append(aud["index"].astype(np.int32))
        pkg = make_package(
            {"bob/slot": np.array(slot, dtype=np.int32), "bob/basis": np.array(basis, dtype=np.uint8),
             "bob/outcome": np.array(outcome, dtype=np.int8), "alice_hidden/action_plus": np.array(action),
             "alice_hidden/joint_index": np.array(index), "truth/symbol": symbols.astype(np.uint8)},
            {"kind": "keyed_pair_stream", "model": StandardQM().describe(), "basis_catalog": list(BASES),
             "keys": protocol.keys.describe(), "t_bob": e6["t_bob"], "n_slots": e6["n_slots"]},
            hidden_meta={"condition": cond, "seed": seed, "scenario": scen.label, "sampler": "bob_first",
                         "nonlocal_elements": scen.nonlocal_elements(), "laws_fingerprint": before[name],
                         "stream_tags": ["order|AU6", "bob|AU6", "source|AU6"]})
        paths.append(write_package(pkg, out_dir / "packages" / f"pkg_{pkg_no:02d}"))
    # ---- analysis: Bob-side reads only, scores first
    v = cfg6["vectron"]
    dec = s6.VectronKeyDecoder(protocol.keys, len(BASES), v["dimension"], v["codebook_seed"])
    scored, checks = [], []
    for p in paths:
        r = read_package(p, groups=("bob",))
        a = r["arrays"]
        checks.append({"groups": sorted({k.split("/")[0] for k in a}), "hidden_meta_returned": "hidden_meta" in r["manifest"],
                       "seed_visible": "seed" in r["manifest"].get("meta", {}) or "hidden_meta" in r["manifest"]})
        scored.append((p, dec.scores(a["bob/basis"], a["bob/slot"], a["bob/outcome"]),
                       s6.matched_filter(protocol.keys, a["bob/slot"], a["bob/outcome"])))
    per: dict = {}
    for p, vs, mf in scored:                                             # labels and conditions only now
        r = read_package(p, groups=("truth",))
        cond = r["manifest"]["hidden_meta"]["condition"]
        d = per.setdefault(s6._cond_name(cond), {"condition": cond, "vectron": [], "mf": [], "y": []})
        d["vectron"].extend(vs.tolist())
        d["mf"].extend(mf.tolist())
        d["y"].extend(r["arrays"]["truth/symbol"].astype(int).tolist())
    res = {}
    for name, d in per.items():
        y = np.array(d["y"])
        res[name] = {"condition": d["condition"], "positive_control": bool(d["condition"].get("positive_control")),
                     "vectron": auc_summary(np.array(d["vectron"]), y, cfg["detection"]["tost_delta"]),
                     "mf": auc_summary(np.array(d["mf"]), y, cfg["detection"]["tost_delta"])}
    # ---- seed oracle on the new packages (adversarial: uses the HIDDEN seed)
    oracle: dict = {}
    for p in paths:
        r = read_package(p, groups=("bob", "truth"))
        hm = r["manifest"]["hidden_meta"]
        name = s6._cond_name(hm["condition"])
        laws = s6.slot_laws(cfg6, hm["condition"])[0]
        rb, rs = stream(hm["seed"], "bob", "AU6", name), stream(hm["seed"], "source", "AU6", name)
        sc = []
        for j in range(r["arrays"]["bob/outcome"].shape[0]):
            pred = {y: keyed_series(laws, protocol.keys, y, e6["n_slots"], copy.deepcopy(rb), copy.deepcopy(rs),
                                    sampler="bob_first")[0] for y in (0, 1)}
            keyed_series(laws, protocol.keys, 0, e6["n_slots"], rb, rs, sampler="bob_first")
            o = r["arrays"]["bob/outcome"][j]
            sc.append(float(np.mean(o == pred[1].outcome) - np.mean(o == pred[0].outcome)))
        d = oracle.setdefault(name, {"scores": [], "y": []})
        d["scores"].extend(sc)
        d["y"].extend(r["arrays"]["truth/symbol"].astype(int).tolist())
    after = {s6._cond_name(c): s6.laws_fingerprint(s6.slot_laws(cfg6, c)[0]) for c in cfg6["conditions"]}
    roundtrip = all(read_package(p)["arrays"] for p in paths)
    return {"packages": [p.name for p in paths], "bob_reads": checks, "conditions": res,
            "seed_oracle": {k: auc_summary(np.array(d["scores"]), np.array(d["y"])) for k, d in oracle.items()},
            "fingerprints_identical": before == after, "roundtrip_ok": bool(roundtrip)}


# =========================================================================== AU7 (S3 E6 rerun)
def au7(cfg: dict) -> dict:
    c3 = copy.deepcopy(cfg["_s3"])
    c3["seeds"] = list(cfg["seeds_e6_rerun"])
    c3["e6"]["sampler"] = "bob_first"
    return s3.e6(c3)


# =========================================================================== AU8 (S4 reclassified)
def au8(cfg: dict) -> dict:
    c4 = cfg["_s4"]
    nd = cfg["nonlinear_decomposition"]
    th = math.radians(nd["angle_deg"])
    ax = (math.sin(th), 0.0, math.cos(th))
    meas = pauli_measurement(ax)
    chan = QChannel([k for b in meas.branches for k in b.kraus], "same projectors, no record")
    base = s4._pair_scenario()
    acts = {"idle": Protocol("A", ("A",)),
            "measurement_2_branches": Protocol("A", ("A",), operations=[(0.0, meas, "A", "m")]),
            "channel_1_branch": Protocol("A", ("A",), operations=[(0.0, chan, "A", "c")])}
    t_after = [0.0]
    rho_m = average(StandardQM().branches(base.with_protocol(acts["measurement_2_branches"]), t_after)[-1]).matrix
    rho_c = average(StandardQM().branches(base.with_protocol(acts["channel_1_branch"]), t_after)[-1]).matrix
    dec = {"rho_ab_measurement_vs_channel": trace_distance(rho_m, rho_c), "by_model": {}}
    for key, model in (("standard", StandardQM()), ("nonlinear_reduced", NonlinearQM(nd["epsilon"], "B", "z", "reduced")),
                       ("nonlinear_branchwise", NonlinearQM(nd["epsilon"], "B", "z", "branchwise"))):
        trees = {n: model.branches(base.with_protocol(p), nd["times"], max_step=c4["max_step"]) for n, p in acts.items()}
        dec["by_model"][key] = {n: [trace_distance(average(trees[n][i]).ptrace("B").matrix,
                                                   average(trees["idle"][i]).ptrace("B").matrix)
                                    for i in range(len(nd["times"]))] for n in acts if n != "idle"}
    i1 = nd["times"].index(1.0)
    dec["analytic_d_bob_t1"] = abs(math.sin(th) * math.sin(2 * nd["epsilon"] * math.cos(th) * 1.0)) / 2
    dec["branchwise_measurement_t1"] = dec["by_model"]["nonlinear_branchwise"]["measurement_2_branches"][i1]
    m1 = s4.m1(c4)
    for fam, axes in c4["bell"]["families"].items():
        for delta in (0.0, 0.6):
            tb = TonerBacon(delta, communicate=False)
            box, se = tb.box(axes["alice"], axes["bob"], c4["toner_bacon"]["n"], stream(cfg["seeds"][0], "AU8", fam, delta))
            d = box.describe()
            d["mc_se_entry"] = se
            d["signalling_a_to_b_beyond_noise"] = d["signalling_a_to_b"] > max(1e-9, 6 * se)
            m1[fam][f"toner_bacon_delta={delta:g}_bit_cut"] = d
    m2 = s4.m2(c4)
    return {"decomposition": dec, "boxes": m1, "alice_bob": m2}


# =========================================================================== predictions
def evaluate(cfg: dict, R: dict) -> list[dict]:
    out = []
    det = cfg["detection"]

    def add(pid, passed, values):
        spec = next(p for p in cfg["predictions"] if p["id"] == pid)
        out.append({"id": pid, "experiment": spec["experiment"], "statement": spec["statement"], "passed": bool(passed),
                    "values": values})

    if "AU1" in R:
        M = R["AU1"]
        sc_ok = all(r["category"] == r["expected_category"] and not r["unlabelled"] for r in M["scenarios"])
        mo_ok = all(m["category"] == m["expected_category"] for m in M["models"].values())
        add("AU1", sc_ok and mo_ok and not M["collapse_multi_subsystem_terms"],
            {"scenarios": len(M["scenarios"]), "scenarios_ok": sc_ok, "models_ok": mo_ok,
             "category_2_scenarios": sum(r["category"] == 2 for r in M["scenarios"]),
             "unlabelled_terms": sum(len(r["unlabelled"]) for r in M["scenarios"]),
             "collapse_multi_subsystem_terms": len(M["collapse_multi_subsystem_terms"])})
    if "AU2" in R:
        M = R["AU2"]
        w = M["worst"]
        add("AU2", M["max_completeness_error"] <= 1e-12 and M["min_choi_eig"] >= -1e-12 and M["min_gksl_rate"] >= 0
            and w["prob_sum_error"] <= 1e-10 and w["trace_error"] <= 1e-10 and w["hermiticity_error"] <= 1e-10
            and w["min_eig"] >= -1e-10,
            {"max_completeness_error": M["max_completeness_error"], "min_choi_eig": M["min_choi_eig"],
             "min_gksl_rate": M["min_gksl_rate"], "trajectories": M["n_trajectories"], **w})
    if "AU3" in R:
        M = R["AU3"]["by_delta"]
        ks = sorted(M, key=float)
        cut_ok = all(M[k]["bit_cut"]["bob_outputs_identical_across_alice_axes"] and M[k]["bit_cut"]["max_signalling"] == 0
                     and abs(M[k]["bit_cut"]["chsh"]) <= 2 + M[k]["bit_cut"]["chsh_se_bound"] for k in ks)
        bit_diff = all(not M[k]["bit"]["bob_outputs_identical_across_alice_axes"] for k in ks)
        sig = [M[k]["bit"]["max_signalling"] for k in ks]
        se6 = 6 * M[ks[0]]["se_difference"]
        add("AU3", cut_ok and bit_diff and sig[0] <= se6 and all(s > se6 for s in sig[1:]) and all(np.diff(sig[1:]) > 0),
            {"cut_identical_and_zero": cut_ok, "bit_outputs_differ": bit_diff, "bit_signalling": dict(zip(ks, sig)),
             "six_se": se6, "cut_chsh": {k: M[k]["bit_cut"]["chsh"] for k in ks}})
    if "AU4" in R:
        M = R["AU4"]["conditions"]
        bf_local = all(r["bob_first"]["differing_slots"] == 0 for r in M.values() if not r["positive_control"])
        bf_pos = all(r["bob_first"]["differing_slots"] > 0 for r in M.values() if r["positive_control"])
        jv_rec = all(r["joint_v1"]["differing_slots"] > 0 for r in M.values() if not r["positive_control"] and r["alice_records"])
        jv_norec = all(r["joint_v1"]["differing_slots"] == 0 for r in M.values()
                       if not r["positive_control"] and not r["alice_records"])
        add("AU4", bf_local and bf_pos and jv_rec and jv_norec and R["AU4"]["bob_first_gof_min_holm_p"] > 0.01,
            {"bob_first_local_identical": bf_local, "bob_first_positive_differ": bf_pos,
             "joint_v1_differs_with_records": jv_rec, "joint_v1_identical_without_records": jv_norec,
             "gof_min_holm_p": R["AU4"]["bob_first_gof_min_holm_p"]})
    if "AU5" in R:
        M = R["AU5"]["conditions"]
        order = all(v["truth_from_seed_exact_packages"] == v["packages"] for v in M.values())
        replay = all(v["basis_replay_exact"] for v in M.values())
        rec = [v["key_attack"]["auc"] for v in M.values() if v["alice_records"] and not v["positive_control"]]
        norec = [v["key_attack"]["auc"] for v in M.values() if not v["alice_records"] and not v["positive_control"]]
        add("AU5", order and replay and rec and min(rec) >= 0.99 and all(a == 0.5 for a in norec),
            {"truth_regenerated_all": order, "basis_replay_exact": replay, "attack_auc_with_records": rec,
             "attack_auc_without_records": norec,
             "packages": sum(v["packages"] for v in M.values())})
    if "AU6" in R:
        M = R["AU6"]
        C = M["conditions"]
        reads_ok = all(c["groups"] == ["bob"] and not c["hidden_meta_returned"] and not c["seed_visible"] for c in M["bob_reads"])
        names_ok = all(p.startswith("pkg_") for p in M["packages"])
        loc = [v for v in C.values() if not v["positive_control"]]
        pos = [v for v in C.values() if v["positive_control"]]
        ph = holm([v[d]["p_two_sided"] for v in loc for d in ("vectron", "mf")])
        diff = max(abs(v["vectron"]["auc"] - v["mf"]["auc"]) for v in C.values())
        oracle_local = [M["seed_oracle"][k]["auc"] for k, v in C.items() if not v["positive_control"]]
        add("AU6", reads_ok and names_ok and M["fingerprints_identical"] and M["roundtrip_ok"]
            and all(v[d]["chance_equivalent"] for v in loc for d in ("vectron", "mf")) and float(np.min(ph)) > det["holm_alpha"]
            and all(abs(v[d]["auc"] - 0.5) > det["positive_control_min_abs_auc_shift"] for v in pos for d in ("vectron", "mf"))
            and diff <= 0.03 and all(a == 0.5 for a in oracle_local),
            {"bob_reads_clean": reads_ok, "opaque_names": names_ok, "fingerprints_identical": M["fingerprints_identical"],
             "local_auc_vectron": [v["vectron"]["auc"] for v in loc], "local_auc_mf": [v["mf"]["auc"] for v in loc],
             "local_min_holm_p": float(np.min(ph)), "positive_auc_vectron": [v["vectron"]["auc"] for v in pos],
             "positive_auc_mf": [v["mf"]["auc"] for v in pos], "max_abs_auc_difference": diff,
             "seed_oracle_local_auc": oracle_local})
    if "AU7" in R:
        M = R["AU7"]
        C = M["conditions"]
        loc = [(k, d) for k, v in C.items() if not v["positive_control"] for d in ("mf_delta", "kh_delta", "marginal_mean")]
        eq = all(C[k]["pooled"][d]["chance_equivalent"] for k, d in loc)
        pmin = min(M["holm_local_auc"].values())
        pos = {k: {d: C[k]["pooled"][d]["auc"] for d in ("mf_delta", "kh_delta")} for k, v in C.items() if v["positive_control"]}
        pos_ok = all(abs(a - 0.5) > det["positive_control_min_abs_auc_shift"] for v in pos.values() for a in v.values())
        gmin = min(M["holm_mc_gof"].values())
        add("AU7", eq and pmin > det["holm_alpha"] and pos_ok and gmin > 0.01,
            {"local_chance_equivalent": eq, "local_min_holm_p": pmin, "positive_auc": pos, "gof_min_holm_p": gmin,
             "local_auc_range": [min(C[k]["pooled"][d]["auc"] for k, d in loc), max(C[k]["pooled"][d]["auc"] for k, d in loc)]})
    if "AU8" in R:
        M = R["AU8"]
        D = M["decomposition"]
        bm = D["by_model"]
        a_ok = (abs(D["branchwise_measurement_t1"] - D["analytic_d_bob_t1"]) <= 1e-9 and D["rho_ab_measurement_vs_channel"] <= 1e-12
                and max(bm["nonlinear_branchwise"]["channel_1_branch"]) <= 1e-12
                and all(max(x) <= 1e-12 for k in ("standard", "nonlinear_reduced") for x in bm[k].values()))
        cat1_exact, cat1_mc, nonzero_cat = 0.0, True, set()
        for fam, table in M["boxes"].items():
            for k, d in table.items():
                sig = max(d["signalling_a_to_b"], d["signalling_b_to_a"])
                beyond = d["signalling_a_to_b_beyond_noise"]
                if d["category"] == ENTANGLEMENT_ONLY:
                    if d["mc_se_entry"] > 0:
                        cat1_mc &= not beyond
                    else:
                        cat1_exact = max(cat1_exact, sig)
                if beyond:
                    nonzero_cat.add(d["category"])
        for key, res in M["alice_bob"].items():
            if res["category"] == ENTANGLEMENT_ONLY:
                cat1_exact = max(cat1_exact, max(a["max"]["d_bob"] for a in res["actions"].values()))
            elif any(a["max"]["d_bob"] > 1e-10 for a in res["actions"].values()):
                nonzero_cat.add(res["category"])
        ch = M["boxes"]["chsh"]
        d_ok = (abs(ch["pr_box"]["chsh"] - 4) <= 1e-12 and ch["pr_box"]["signalling_a_to_b"] <= 1e-12
                and abs(ch["signalling_control"]["signalling_a_to_b"] - 1) <= 1e-12 and not ch["signalling_control"]["bell_violation"])
        add("AU8", a_ok and cat1_exact <= 1e-10 and cat1_mc and nonzero_cat <= {EXPLICIT_CHANNEL} and d_ok,
            {"branchwise_measurement_t1": D["branchwise_measurement_t1"], "analytic": D["analytic_d_bob_t1"],
             "branchwise_channel_max": max(bm["nonlinear_branchwise"]["channel_1_branch"]),
             "rho_ab_measurement_vs_channel": D["rho_ab_measurement_vs_channel"],
             "category1_exact_max": cat1_exact, "category1_mc_within_noise": cat1_mc,
             "categories_with_signal": sorted(nonzero_cat), "pr_chsh": ch["pr_box"]["chsh"],
             "signalling_box_chsh": ch["signalling_control"]["chsh"]})
    return out


# =========================================================================== report and CLI
def report_markdown(cfg: dict, R: dict, preds: list[dict], meta: dict) -> str:
    f = s3._fmt
    L = ["# QHKC-sim — аудит S3, S4, S6 (исследовательский прогон)", "",
         f"Конфигурация `{meta['config']}` (sha256 `{meta['config_sha256'][:16]}…`), коммит `{meta['git_commit']}`, "
         f"время {meta['elapsed_s']:.0f} с. Отчёт сгенерирован автоматически; разбор — docs/qhkc_sim/AUDIT.md.", "",
         "## Предсказания (записаны до прогона)", "", "| ID | Что | Итог | Ключевые значения |", "|---|---|---|---|"]
    for p in preds:
        vals = "; ".join(f"{k} = {f(v)}" for k, v in p["values"].items() if not isinstance(v, (dict, list)))
        L.append(f"| {p['id']} | {p['experiment']} | {'подтверждено' if p['passed'] else '**не подтверждено**'} | {vals} |")
    if "AU1" in R:
        L += ["", "## AU1 — инвентаризация каналов", "", "| сценарий | категория | ожидалось | помеченные / найденные связи |",
              "|---|---|---|---|"]
        for r in R["AU1"]["scenarios"]:
            L.append(f"| {r['scenario']} | {r['category']} | {r['expected_category']} | {', '.join(r['nonlocal_elements']) or '—'} |")
        L += ["", "| модель | категория | ожидалось | каналы |", "|---|---|---|---|"]
        for k, m in R["AU1"]["models"].items():
            L.append(f"| {k} | {m['category']} | {m['expected_category']} | "
                     f"{'; '.join(c['kind'] + ' ' + c['direction'] for c in m['channels']) or '—'} |")
    if "AU3" in R:
        L += ["", "## AU3 — Тонер–Бэкон: бит включён / перерезан", "",
              "| δ | сигнал (бит) | выходы Боба не зависят от оси Алисы (бит) | сигнал (бит перерезан) | не зависят (перерезан) | CHSH (перерезан) |",
              "|---|---|---|---|---|---|"]
        for k, r in R["AU3"]["by_delta"].items():
            L.append(f"| {k} | {r['bit']['max_signalling']:.4f} | {f(r['bit']['bob_outputs_identical_across_alice_axes'])} | "
                     f"{r['bit_cut']['max_signalling']:.4f} | {f(r['bit_cut']['bob_outputs_identical_across_alice_axes'])} | "
                     f"{r['bit_cut']['chsh']:.4f} |")
    if "AU4" in R:
        L += ["", "## AU4 — генератор записей Боба: символ 0 против символа 1 при одинаковой случайности", "",
              "| условие | у Алисы есть запись | положит. контроль | точный TV Боба | различающихся слотов bob_first | joint_v1 |",
              "|---|---|---|---|---|---|"]
        for k, r in R["AU4"]["conditions"].items():
            L.append(f"| {k} | {f(r['alice_records'])} | {f(r['positive_control'])} | {r['exact_bob_tv']:.1e} | "
                     f"{r['bob_first']['differing_slots']} / {r['bob_first']['slots_compared']} | "
                     f"{r['joint_v1']['differing_slots']} / {r['joint_v1']['slots_compared']} |")
    if "AU5" in R:
        L += ["", "## AU5 — атака через seed на старые пакеты S6 (формат v1, только чтение)", "",
              "| условие | у Алисы есть запись | порядок символов восстановлен из seed | AUC атаки на ключ |", "|---|---|---|---|"]
        for k, v in R["AU5"]["conditions"].items():
            L.append(f"| {k} | {f(v['alice_records'])} | {v['truth_from_seed_exact_packages']}/{v['packages']} | "
                     f"{v['key_attack']['auc']:.4f} |")
    if "AU6" in R:
        L += ["", "## AU6 — повтор S6: экспорт v2, генератор bob_first", "",
              "| условие | AUC Vectron | AUC MF | AUC атаки через seed |", "|---|---|---|---|"]
        for k, v in R["AU6"]["conditions"].items():
            L.append(f"| {k} | {v['vectron']['auc']:.4f} | {v['mf']['auc']:.4f} | {R['AU6']['seed_oracle'][k]['auc']:.4f} |")
    if "AU7" in R:
        L += ["", "## AU7 — повтор S3 E6 с генератором bob_first", "",
              "| условие | точный TV Боба | AUC mf_delta | AUC kh_delta | AUC marginal | AUC mf_energy |", "|---|---|---|---|---|---|"]
        for k, v in R["AU7"]["conditions"].items():
            p = v["pooled"]
            L.append(f"| {k} | {v['exact_bob_tv']:.1e} | {p['mf_delta']['auc']:.4f} | {p['kh_delta']['auc']:.4f} | "
                     f"{p['marginal_mean']['auc']:.4f} | {p['mf_energy']['auc']:.4f} |")
    if "AU8" in R:
        D = R["AU8"]["decomposition"]
        L += ["", "## AU8 — S4 после переклассификации", "", "### Зависимость нелинейной модели от разложения на ветви", "",
              f"ρ_AB после измерения (среднее) и после канала с теми же проекторами: D = {D['rho_ab_measurement_vs_channel']:.1e}.", "",
              "| модель | действие | d(ρ_B) по времени " + str(cfg["nonlinear_decomposition"]["times"]) + " |", "|---|---|---|"]
        for m, acts in D["by_model"].items():
            for n, xs in acts.items():
                L.append(f"| {m} | {n} | {', '.join(f'{x:.2e}' for x in xs)} |")
        L += ["", "### Ящики Белла: категория, нарушение Белла и сигнал — раздельно", ""]
        for fam, table in R["AU8"]["boxes"].items():
            L += [f"семейство `{fam}`", "", "| модель | категория | CHSH | нарушение Белла | сигнал A→B | сверх шума |",
                  "|---|---|---|---|---|---|"]
            for k, d in table.items():
                L.append(f"| {k} | {d['category']} | {d['chsh']:.4f} | {f(d['bell_violation'])} | {d['signalling_a_to_b']:.2e} | "
                         f"{f(d['signalling_a_to_b_beyond_noise'])} |")
            L.append("")
        L += ["### Анализатор Alice → Bob по моделям", "", "| модель | категория | max d(ρ_B) | категории действий |", "|---|---|---|---|"]
        for k, res in R["AU8"]["alice_bob"].items():
            cats = sorted({a["category"] for a in res["actions"].values()})
            L.append(f"| {k} | {res['category']} | {max(a['max']['d_bob'] for a in res['actions'].values()):.2e} | {', '.join(cats)} |")
    return "\n".join(L) + "\n"


RUNNERS = ("AU1", "AU2", "AU3", "AU4", "AU5", "AU6", "AU7", "AU8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/qhkc_sim_audit.json")
    ap.add_argument("--out", default="reports/QHKC_sim_audit")
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    out = Path(args.out)
    targets = [out / "audit_results.json", out / "audit_report.md"]
    if any(t.exists() for t in targets) or (out / "packages").exists():
        print(f"refusing to overwrite existing results in {out}", file=sys.stderr)
        return 2
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    fns = {"AU1": au1, "AU2": au2, "AU3": au3, "AU4": au4, "AU5": au5, "AU6": lambda c: au6(c, out), "AU7": au7, "AU8": au8}
    t0 = time.time()
    R, timing = {}, {}
    for key in RUNNERS:
        if only and key not in only:
            continue
        t = time.time()
        R[key] = fns[key](cfg)
        timing[key] = time.time() - t
        print(f"{key}: {timing[key]:.1f} s", flush=True)
    R["_timing_s"] = timing
    preds = evaluate(cfg, R)
    meta = {"config": str(cfg_path).replace("\\", "/"), "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
            "git_commit": s3._git_commit(), "elapsed_s": time.time() - t0, "python": sys.version.split()[0],
            "numpy": np.__version__, "platform": platform.platform(), "only": only or list(RUNNERS),
            "categories": {str(k): v for k, v in NAMES.items()}}
    out.mkdir(parents=True, exist_ok=True)
    targets[0].write_text(json.dumps(s3._jsonable({"meta": meta, "predictions": preds, "results": R}), ensure_ascii=False,
                                     indent=1), encoding="utf-8", newline="\n")
    targets[1].write_text(report_markdown(cfg, R, preds, meta), encoding="utf-8", newline="\n")
    for p in preds:
        print(f"{p['id']} {p['experiment']}: {'PASS' if p['passed'] else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
