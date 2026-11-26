"""Exploratory QHKC experiments (NOT confirmatory: no preregistration, no lock).

``run(config)`` executes, with its own exploratory seed (5101-5199; the confirmatory seeds of
stages 4 and 6 are refused):

* X  - exact no-signalling: Bob's law under C0 / K0 / K1 for every family, model, order and source;
* E1 - C1 vs C2 (K0 vs K1) and C0 vs active, pair stream and register, all Bob-local decoders;
* E3 - C3 (switching) and C5 (random sequence): per-frame decoding and transitions;
* E4 - C4 onset / offset: CUSUM calibrated on C0, detection, delay, time profile;
* P  - SYNTHETIC positive control (planted signal, eps grid) through E1, E3, E4;
* N  - negative controls (decoy keys, within-frame shuffle, label permutation, cyclic basis schedule);
* S  - checker sensitivity (an operation on Bob's qubit, not available to Alice);
* J  - two-party oracle (Alice's outcomes, i.e. a classical channel);
* L  - leakage audit.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..config import to_jsonable
from ..rng import RngStreams
from . import controls, decoders
from .exact import no_signalling_check
from .keys import make_keys
from .leakage import run_audit
from .model import (PhysicsConfig, program_constant, program_idle, program_random, program_switching, program_window,
                    simulate)
from .stats import auc_summary, holm, rate_summary
from .view import Protocol

RESERVED_SEEDS = (20261125, 20261126, 20261127, 20261128, 20261130)    # stage 4 and stage 6 confirmatory
EXPLORATORY_SEEDS = range(5101, 5200)

DEFAULT_CONFIG = {
    "seed": 5101, "key_seed": 1, "key_length": 256, "chance_delta": 0.1, "holocube_dimension": 2048,
    "pair": {"n_slots": 4096, "n_train": 100, "n_test": 200},
    "register": {"n_slots": 2048, "n_train": 50, "n_test": 100, "bob_eta": 0.3, "refresh": 0},
    "families": ["projective", "rotation", "flip", "weak", "dephasing", "amplitude_damping"],
    "extra_sources": [{"source": "partial", "alpha": 0.3}, {"source": "phi_plus", "werner_p": 0.3}],
    "extra_source_families": ["projective", "rotation", "amplitude_damping"],
    "register_families": ["projective", "rotation", "weak", "amplitude_damping"],
    "positive_eps": [0.01, 0.02, 0.05],
    "sequence": {"n_series": 100, "eps": [0.02, 0.05]},
    "onset": {"n_slots": 8192, "eps_ref": 0.1, "false_alarm": 0.05, "n_calibration": 200, "n_test": 100,
              "durations_frames": [4, 8, 16], "eps": [0.05, 0.1]},
    "sensitivity": {"family": "bob_side_damping", "params": {"gamma": 0.2}},
    "exact_steps": 6,
}


def _merge(base: dict, over: dict | None) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


class Runner:
    def __init__(self, config: dict | None = None, log=print) -> None:
        self.cfg = _merge(DEFAULT_CONFIG, config)
        seed = int(self.cfg["seed"])
        if seed in RESERVED_SEEDS:
            raise ValueError(f"seed {seed} is a confirmatory seed of stage 4 / 6 and is never used by QHKC")
        if seed not in EXPLORATORY_SEEDS:
            raise ValueError("QHKC exploratory seeds are 5101-5199")
        self.root = RngStreams(seed).child("QHKC")
        self.keys = make_keys(self.cfg["key_seed"], self.cfg["key_length"])
        self.log = log

    def protocol(self, n_slots: int) -> Protocol:
        return Protocol(self.keys, int(n_slots))

    def records(self, protocol, cfg, program_fn, path: tuple, n: int):
        base = self.root
        for p in path:
            base = base.child(str(p))
        return [simulate(protocol, program_fn(i, base.child(str(i))), cfg, base.child(str(i)), "/".join(map(str, path)))
                for i in range(n)]

    # ------------------------------------------------------------------ discrimination
    def discriminate(self, protocol, train: dict, test: dict) -> dict:
        tr = train[0] + train[1]
        ytr = np.r_[np.zeros(len(train[0])), np.ones(len(train[1]))]
        te = test[0] + test[1]
        yte = np.r_[np.zeros(len(test[0])), np.ones(len(test[1]))].astype(int)
        scores = decoders.score_series(te, protocol)
        lr = decoders.RidgeLogistic().fit(decoders.feature_matrix(tr, protocol), ytr)
        scores["logistic"] = lr.score(decoders.feature_matrix(te, protocol))
        hc = decoders.HoloCubeDecoder(self.cfg["holocube_dimension"])
        hc.fit(np.array([decoders.chip_profile(v, protocol) for v in tr]), ytr)
        scores["holocube"] = hc.score(np.array([decoders.chip_profile(v, protocol) for v in te]))
        return {k: auc_summary(s, yte, self.cfg["chance_delta"]) for k, s in scores.items()}

    def cell(self, protocol, cfg, prog0, prog1, path, n_train, n_test):
        recs = {}
        for part, n in (("train", n_train), ("test", n_test)):
            recs[part] = {c: self.records(protocol, cfg, prog, (*path, part, f"class{c}"), n)
                          for c, prog in ((0, prog0), (1, prog1))}
        return recs

    @staticmethod
    def views(recs):
        return {c: [r.bob for r in rs] for c, rs in recs.items()}

    def e1(self) -> dict:
        out = {}
        jobs = []
        pc = self.cfg["pair"]
        for fam in self.cfg["families"]:
            jobs.append(("pair_stream", {"family": fam}, pc))
        for src in self.cfg["extra_sources"]:
            for fam in self.cfg["extra_source_families"]:
                jobs.append(("pair_stream", {"family": fam, **src}, pc))
        rc = self.cfg["register"]
        for fam in self.cfg["register_families"]:
            jobs.append(("register", {"family": fam, "bob_eta": rc["bob_eta"], "refresh": rc["refresh"]}, rc))
        for model, kw, size in jobs:
            cfg = PhysicsConfig(model=model, **kw)
            protocol = self.protocol(size["n_slots"])
            tag = f"{model}/{kw.get('source', 'phi_plus')}" + (f"(w{kw['werner_p']})" if kw.get("werner_p") else "") + \
                  (f"(a{kw['alpha']})" if "alpha" in kw else "") + f"/{kw['family']}"
            t0 = time.perf_counter()
            k = self.cell(protocol, cfg, lambda i, s: program_constant(protocol, 0), lambda i, s: program_constant(protocol, 1),
                          ("E1", tag, "K0_vs_K1"), size["n_train"], size["n_test"])
            res = {"C1_vs_C2": self.discriminate(protocol, self.views(k["train"]), self.views(k["test"]))}
            a = self.cell(protocol, cfg, lambda i, s: program_idle(protocol),
                          lambda i, s: program_constant(protocol, i % 2), ("E1", tag, "C0_vs_active"),
                          size["n_train"], size["n_test"])
            res["C0_vs_active"] = self.discriminate(protocol, self.views(a["train"]), self.views(a["test"]))
            res["config"] = cfg.describe()
            res["seconds"] = time.perf_counter() - t0
            out[tag] = res
            if tag == "pair_stream/phi_plus/projective":
                self._pc_records = k                       # reused by P, N and J
                self._pc_protocol = protocol
            self.log(f"[E1 {tag}] {res['seconds']:.1f}s  K0vsK1 mf_delta AUC {res['C1_vs_C2']['mf_delta']['auc']:.3f}"
                     f"  C0vsActive presence AUC {res['C0_vs_active']['mf_presence']['auc']:.3f}")
        return out

    # ------------------------------------------------------------------ controls
    def positive_and_negative(self) -> dict:
        protocol, k = self._pc_protocol, self._pc_records
        rng = self.root.child("P").get("synthetic_leak")
        out = {"positive": {}, "negative": {}}
        planted = {}
        for eps in self.cfg["positive_eps"]:
            planted[eps] = {part: {c: [controls.plant_signal(r.bob, r.hidden.program, eps, rng) for r in rs]
                                   for c, rs in k[part].items()} for part in ("train", "test")}
            out["positive"][str(eps)] = self.discriminate(protocol, planted[eps]["train"], planted[eps]["test"])
        eps = max(self.cfg["positive_eps"])
        test = planted[eps]["test"]
        yte = np.r_[np.zeros(len(test[0])), np.ones(len(test[1]))].astype(int)
        flat = test[0] + test[1]
        decoy = controls.decoy_protocol(protocol, self.cfg["key_seed"] + 1000)
        out["negative"]["decoy_keys"] = auc_summary(decoders.score_series(flat, decoy)["mf_delta"], yte)
        rand = controls.decoy_protocol(protocol, self.cfg["key_seed"] + 1000, orthogonal=False)
        k, d = protocol.keys, rand.keys
        rho = lambda u, v: float(np.mean(u.astype(float) * v))                            # noqa: E731
        out["negative"]["random_decoy_cross_talk"] = {
            "auc": auc_summary(decoders.score_series(flat, rand)["mf_delta"], yte)["auc"],
            "predicted_mean_shift": eps * ((rho(k.k1, d.k1) - rho(k.k1, d.k0)) - (rho(k.k0, d.k1) - rho(k.k0, d.k0))),
            "note": "random keys correlate with K0 / K1 at ~1/sqrt(L): spread-spectrum cross-talk, not physics"}
        nrng = self.root.child("N").get("permutation")
        shuffled = [controls.shuffle_within_frames(v, protocol, nrng) for v in flat]
        out["negative"]["within_frame_shuffle"] = auc_summary(decoders.score_series(shuffled, protocol)["mf_delta"], yte)
        out["negative"]["label_permutation"] = auc_summary(decoders.score_series(flat, protocol)["mf_delta"],
                                                           nrng.permutation(yte))
        out["negative"]["positive_reference_eps"] = eps
        out["negative"]["positive_reference_auc"] = out["positive"][str(eps)]["mf_delta"]["auc"]
        cfg = PhysicsConfig(bob_schedule="cyclic")
        c = self.cell(protocol, cfg, lambda i, s: program_constant(protocol, 0), lambda i, s: program_constant(protocol, 1),
                      ("N", "cyclic_schedule"), self.cfg["pair"]["n_train"], self.cfg["pair"]["n_test"])
        out["negative"]["cyclic_basis_schedule"] = self.discriminate(protocol, self.views(c["train"]), self.views(c["test"]))
        ua = self.root.child("N").child("generator").get("alice_meas").random(100_000)
        ub = self.root.child("N").child("generator").get("bob_meas").random(100_000)
        out["negative"]["generator_correlation"] = float(np.corrcoef(ua, ub)[0, 1])
        return out

    def sensitivity(self) -> dict:
        s = self.cfg["sensitivity"]
        cfg = PhysicsConfig(family=s["family"], family_params=s["params"], sensitivity=True)
        protocol = self.protocol(self.cfg["pair"]["n_slots"])
        k = self.cell(protocol, cfg, lambda i, st: program_constant(protocol, 0), lambda i, st: program_constant(protocol, 1),
                      ("S", s["family"]), self.cfg["pair"]["n_train"], self.cfg["pair"]["n_test"])
        return {"config": cfg.describe(), "exact": no_signalling_check(cfg, protocol, self.cfg["exact_steps"]),
                "C1_vs_C2": self.discriminate(protocol, self.views(k["train"]), self.views(k["test"]))}

    def two_party(self) -> dict:
        protocol, k = self._pc_protocol, self._pc_records
        test = k["test"][0] + k["test"][1]
        y = np.r_[np.zeros(len(k["test"][0])), np.ones(len(k["test"][1]))].astype(int)
        d = np.array([controls.two_party_scores(r, protocol)["delta"] for r in test])
        return {"oracle_needs": "Alice's outcomes (classical channel)", "auc": auc_summary(d, y),
                "accuracy": rate_summary(int(np.sum((d > 0) == (y == 1))), len(y))}

    # ------------------------------------------------------------------ time structure
    def sequences(self) -> dict:
        n = self.cfg["sequence"]["n_series"]
        protocol = self.protocol(self.cfg["pair"]["n_slots"])
        out = {}
        configs = {"pair_stream/projective": PhysicsConfig(),
                   "register/projective": PhysicsConfig(model="register", bob_eta=self.cfg["register"]["bob_eta"])}
        rng = self.root.child("E3").get("synthetic_leak")
        for scen in ("C3", "C5"):
            for name, cfg in configs.items():
                p = protocol if cfg.model == "pair_stream" else self.protocol(self.cfg["register"]["n_slots"])
                if scen == "C3":
                    fn = lambda i, s, pr=p: program_switching(pr)                       # noqa: E731
                else:
                    fn = lambda i, s, pr=p: program_random(pr, s.get("alice_choice"))   # noqa: E731
                recs = self.records(p, cfg, fn, ("E3", scen, name), n if cfg.model == "pair_stream" else n // 2)
                out[f"{scen}/{name}"] = self._sequence_metrics(p, [(r.bob, r.hidden.program) for r in recs])
                if cfg.model == "pair_stream":
                    for eps in self.cfg["sequence"]["eps"]:
                        pv = [(controls.plant_signal(r.bob, r.hidden.program, eps, rng), r.hidden.program) for r in recs]
                        out[f"{scen}/{name}/POSITIVE_eps{eps}"] = self._sequence_metrics(p, pv)
            self.log(f"[E3 {scen}] BER physics {out[f'{scen}/pair_stream/projective']['bit_error']['rate']:.3f}")
        return out

    def _sequence_metrics(self, protocol, pairs) -> dict:
        errors = total = 0
        f1, f1_null = [], []
        prng = self.root.child("E3").child("null").get("permutation")
        for view, program in pairs:
            _, dec = decoders.decode_frames(view, protocol)
            true = program.symbols
            errors += int(np.sum(dec != true))
            total += true.size
            tt, pt = set(decoders.transitions(true)), set(decoders.transitions(dec))
            f1.append(_f1(tt, pt))
            f1_null.append(_f1(tt, set(decoders.transitions(prng.permutation(dec)))))
        return {"bit_error": rate_summary(errors, total, 0.5), "transition_f1": float(np.mean(f1)),
                "transition_f1_permutation_null": float(np.mean(f1_null)), "series": len(pairs)}

    def onset(self) -> dict:
        o = self.cfg["onset"]
        protocol = self.protocol(o["n_slots"])
        cfg = PhysicsConfig()
        L = protocol.frame_length
        cal = self.records(protocol, cfg, lambda i, s: program_idle(protocol), ("E4", "calibration_C0"), o["n_calibration"])
        stats0 = np.array([decoders.onset_statistic(r.bob, protocol, o["eps_ref"])["max"] for r in cal])
        h = float(np.quantile(stats0, 1 - o["false_alarm"], method="higher"))
        null = self.records(protocol, cfg, lambda i, s: program_idle(protocol), ("E4", "test_C0"), o["n_test"])
        fa = sum(decoders.detect_onset(r.bob, protocol, o["eps_ref"], h)["alarm"] is not None for r in null)
        out = {"threshold": h, "false_alarm_C0": rate_summary(fa, len(null), o["false_alarm"]), "durations": {}}
        rng = self.root.child("E4").get("synthetic_leak")
        for dur in o["durations_frames"]:
            def prog(i, s, dur=dur):
                g = s.get("alice_choice")
                start = int(g.integers(4 * L, 12 * L))
                return program_window(protocol, int(g.integers(0, 2)), start, min(start + dur * L, protocol.n_slots))
            recs = self.records(protocol, cfg, prog, ("E4", f"C4_{dur}"), o["n_test"])
            res = {"physics": self._onset_metrics(protocol, [(r.bob, r.hidden.program) for r in recs], h)}
            for eps in o["eps"]:
                pv = [(controls.plant_signal(r.bob, r.hidden.program, eps, rng), r.hidden.program) for r in recs]
                res[f"POSITIVE_eps{eps}"] = self._onset_metrics(protocol, pv, h)
            prof = np.mean([decoders.decode_frames(r.bob, protocol)[0] * (1 if r.hidden.program.symbols.max() == 1 else -1)
                            for r in recs], axis=0)
            res["physics_time_profile_signed_delta_s"] = prof.tolist()
            out["durations"][str(dur)] = res
            top = res[f"POSITIVE_eps{max(o['eps'])}"]["detected"]["rate"]
            self.log(f"[E4 C4 {dur} frames] detected: physics {res['physics']['detected']['rate']:.2f}, "
                     f"positive eps {max(o['eps'])} {top:.2f}")
        return out

    def _onset_metrics(self, protocol, pairs, h) -> dict:
        eps = self.cfg["onset"]["eps_ref"]
        det = correct = early = 0
        delays, on_err, off_err = [], [], []
        for view, program in pairs:
            r = decoders.detect_onset(view, protocol, eps, h)
            act = np.nonzero(program.active)[0]
            start, stop = int(act[0]), int(act[-1]) + 1
            early += int(r["alarm"] is not None and r["alarm"] < start)
            if r["alarm"] is not None and r["alarm"] >= start:
                det += 1
                delays.append(r["alarm"] - start)
                on_err.append(r["onset"] - start)
                if r["offset"] is not None:
                    off_err.append(r["offset"] - stop)
                correct += int(r["symbol"] == int(program.symbols.max()))
        n = len(pairs)
        return {"detected": rate_summary(det, n, None), "alarm_before_onset": rate_summary(early, n, None),
                "symbol_correct_given_detection": rate_summary(correct, det, 0.5)
                if det else None, "delay_slots_median": float(np.median(delays)) if delays else None,
                "onset_error_median": float(np.median(on_err)) if on_err else None,
                "offset_error_median": float(np.median(off_err)) if off_err else None}

    # ------------------------------------------------------------------ exact / audit
    def exact(self) -> dict:
        protocol = self.protocol(self.cfg["pair"]["n_slots"])
        out = []
        sources = [{"source": "phi_plus"}] + self.cfg["extra_sources"]
        models = [("pair_stream", {}), ("register", {"bob_eta": 0.3, "refresh": 0}), ("register", {"bob_eta": 1.0, "refresh": 4})]
        for fam in self.cfg["families"]:
            for src in sources:
                for model, kw in models:
                    for order in ("alice_first", "bob_first"):
                        cfg = PhysicsConfig(model=model, family=fam, order=order, **kw, **src)
                        r = no_signalling_check(cfg, protocol, self.cfg["exact_steps"])
                        out.append({"family": fam, "model": model, **kw, **src, "order": order, **r})
        return {"checks": out, "max_bob_tv": max(x["bob_law_max_tv"] for x in out),
                "min_joint_tv": min(x["joint_law_tv_K0_vs_K1"] for x in out),
                "min_joint_tv_chip": min(x["joint_law_tv_chip_plus_vs_minus"] for x in out),
                "max_marginal_shift": max(x["bob_marginal_max_shift"] for x in out)}

    def audit(self) -> dict:
        out = {}
        for fam in self.cfg["families"]:
            p = self.protocol(self.cfg["pair"]["n_slots"])
            out[f"pair_stream/{fam}"] = run_audit(p, PhysicsConfig(family=fam), lambda: self.root.child("L").child(fam))
        p = self.protocol(self.cfg["register"]["n_slots"])
        out["register/projective"] = run_audit(p, PhysicsConfig(model="register", bob_eta=0.3),
                                               lambda: self.root.child("L").child("register"))
        return out

    # ------------------------------------------------------------------ all
    def run(self) -> dict:
        t0 = time.perf_counter()
        res = {"status": "exploratory", "config": self.cfg, "keys": self.keys.describe()}
        for name, fn in (("X_exact", self.exact), ("L_audit", self.audit), ("E1_discrimination", self.e1),
                         ("P_N_controls", self.positive_and_negative), ("S_sensitivity", self.sensitivity),
                         ("J_two_party", self.two_party), ("E3_sequences", self.sequences), ("E4_onset", self.onset)):
            t = time.perf_counter()
            res[name] = fn()
            self.log(f"== {name}: {time.perf_counter() - t:.1f}s")
        res["physics_family"] = physics_family(res)
        res["runtime_seconds"] = time.perf_counter() - t0
        return res


def _f1(true: set, pred: set) -> float:
    if not true and not pred:
        return 1.0
    tp = len(true & pred)
    return 2 * tp / (len(true) + len(pred)) if (true or pred) else 0.0


def physics_family(res: dict) -> dict:
    """Holm over every Bob-local AUC test of the standard model (E1); synthetic / oracle / sensitivity excluded."""
    cells = [(f"{tag}/{contrast}/{dec}", s["p_two_sided"], s["auc"], s["chance_equivalent"])
             for tag, r in res["E1_discrimination"].items() for contrast in ("C1_vs_C2", "C0_vs_active")
             for dec, s in r[contrast].items()]
    adj = holm([c[1] for c in cells])
    rows = [{"test": c[0], "auc": c[2], "p": c[1], "p_holm": float(a), "chance_equivalent": c[3]} for c, a in zip(cells, adj)]
    return {"tests": len(rows), "rejected_at_0.01": [r["test"] for r in rows if r["p_holm"] < 0.01],
            "min_p_holm": float(min(adj)), "chance_equivalent": sum(r["chance_equivalent"] for r in rows),
            "max_abs_auc_minus_half": float(max(abs(r["auc"] - 0.5) for r in rows)), "rows": rows}


def save(res: dict, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    js = out_dir / "qhkc_results.json"
    js.write_text(json.dumps(to_jsonable(res), indent=1, allow_nan=True), encoding="utf-8")
    md = out_dir / "qhkc_report.md"
    md.write_text(report_markdown(res), encoding="utf-8")
    return {"results": js, "report": md}


def report_markdown(res: dict) -> str:
    L = [f"# QHKC exploratory run (seed {res['config']['seed']}) - NOT confirmatory", "",
         f"keys: L = {res['keys']['length']}, key_seed {res['keys']['key_seed']}, <K0,K1>/L = "
         f"{res['keys']['cross_correlation']:+.4f}, sha256 {res['keys']['sha256'][:16]}; runtime {res['runtime_seconds']:.0f} s", ""]
    x = res["X_exact"]
    L += ["## X. Exact no-signalling (standard model)", "",
          f"{len(x['checks'])} configurations (6 families x 3 sources x 3 models x 2 orders, {res['config']['exact_steps']} slots, "
          f"all histories, programs C0 / K0 / K1 / all-chip+ / all-chip-): max TV(Bob's law) = {x['max_bob_tv']:.1e}; "
          f"min TV(joint law, chip+ vs chip-) = {x['min_joint_tv_chip']:.3f}; "
          f"max |rho_B shift| = {x['max_marginal_shift']:.1e}", ""]
    L += ["## L. Leakage audit", "", "| configuration | passed | Bob's outcomes C0/C1/C2 identical (bob_first, same streams) |",
          "|---|---|---|"]
    L += [f"| {k} | {v['passed']} | {v['common_randomness']['identical']} |" for k, v in res["L_audit"].items()]
    decs = list(next(iter(res["E1_discrimination"].values()))["C1_vs_C2"])
    for contrast in ("C1_vs_C2", "C0_vs_active"):
        L += ["", f"## E1. {contrast}: AUC of Bob-local decoders (standard model)", "",
              "| configuration | " + " | ".join(decs) + " |", "|---|" + "---|" * len(decs)]
        for tag, r in res["E1_discrimination"].items():
            L.append(f"| {tag} | " + " | ".join(f"{r[contrast][d]['auc']:.3f}" for d in decs) + " |")
    pf = res["physics_family"]
    L += ["", f"Holm over {pf['tests']} physical tests: rejected at 0.01: {pf['rejected_at_0.01'] or 'none'}; "
          f"min p_Holm {pf['min_p_holm']:.3f}; max |AUC - 0.5| {pf['max_abs_auc_minus_half']:.3f}; "
          f"TOST |AUC - 0.5| < {res['config']['chance_delta']}: {pf['chance_equivalent']} / {pf['tests']}", ""]
    pn = res["P_N_controls"]
    L += ["## P. SYNTHETIC positive control (planted signal; not physics)", "", "| eps | mf_delta | logistic | holocube |",
          "|---|---|---|---|"]
    L += [f"| {e} | {r['mf_delta']['auc']:.3f} | {r['logistic']['auc']:.3f} | {r['holocube']['auc']:.3f} |"
          for e, r in pn["positive"].items()]
    neg = pn["negative"]
    L += ["", f"## N. Negative controls (on the planted eps = {neg['positive_reference_eps']} data, AUC there "
          f"{neg['positive_reference_auc']:.3f})", "",
          f"decoy keys {neg['decoy_keys']['auc']:.3f}; within-frame shuffle {neg['within_frame_shuffle']['auc']:.3f}; "
          f"label permutation {neg['label_permutation']['auc']:.3f}; cyclic basis schedule (physics) mf_delta "
          f"{neg['cyclic_basis_schedule']['mf_delta']['auc']:.3f}; corr(Alice stream, Bob stream) {neg['generator_correlation']:+.4f}", ""]
    s = res["S_sensitivity"]
    L += ["## S. Checker sensitivity (operation on BOB's qubit - not available to Alice)", "",
          f"exact TV(Bob's law) = {s['exact']['bob_law_max_tv']:.3f}; mf_delta[Z] AUC {s['C1_vs_C2']['mf_delta[Z]']['auc']:.3f}; "
          f"mf_delta AUC {s['C1_vs_C2']['mf_delta']['auc']:.3f}; logistic {s['C1_vs_C2']['logistic']['auc']:.3f}", ""]
    j = res["J_two_party"]
    L += ["## J. Two-party oracle (Alice's outcomes = classical channel)", "",
          f"AUC {j['auc']['auc']:.3f}; accuracy {j['accuracy']['rate']:.3f}", "", "## E3. Sequences", "",
          "| scenario | bit error | 95 % CI | p vs 0.5 | transition F1 | F1 permutation null |", "|---|---|---|---|---|---|"]
    for k, v in res["E3_sequences"].items():
        be = v["bit_error"]
        L.append(f"| {k} | {be['rate']:.3f} | [{be['ci95'][0]:.3f}, {be['ci95'][1]:.3f}] | {be['p_two_sided_vs']['p']:.3g} | "
                 f"{v['transition_f1']:.3f} | {v['transition_f1_permutation_null']:.3f} |")
    o = res["E4_onset"]
    L += ["", "## E4. Onset / offset (CUSUM, threshold from C0 at false alarm 0.05)", "",
          f"threshold {o['threshold']:.3f}; false alarm on fresh C0 {o['false_alarm_C0']['rate']:.3f}", "",
          "| duration (frames) | data | detected | median delay (slots) | median onset error | median offset error |",
          "|---|---|---|---|---|---|"]
    for dur, r in o["durations"].items():
        for k in [k for k in r if not k.startswith("physics_time")]:
            m = r[k]
            L.append(f"| {dur} | {k} | {m['detected']['rate']:.3f} | {m['delay_slots_median']} | {m['onset_error_median']} | "
                     f"{m['offset_error_median']} |")
    return "\n".join(L) + "\n"
