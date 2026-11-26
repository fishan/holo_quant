"""QHKC KH-v1: key-driven HoloCube decoder versus the key matched filter (exploratory, NOT confirmatory).

    PYTHONPATH=src python -m holo_quant.qhkc.key_holocube_experiment [--config PATH] [--out reports] [--quick]

Every decoder receives the SAME blinded Bob-only views (``BobView`` without the synthetic flag) and the
SAME agreed keys; no decoder is trained and no decoder receives a label. Labels are used only by the
evaluation functions of ``stats``. Blocks:

* A  audit: leakage audit incl. the key decoder; key and decoder fingerprints before / after the run;
* X  exact: law of each decoder's output under C0 / K0 / K1 / chip+ / chip- (exact enumeration);
* N  standard quantum model: C1 vs C2 per configuration, C0 decisions, Bob's marginal frequencies;
* P  synthetic positive control (eps grid) on the projective pair-stream series; MF, KH, sweep, diagnostics;
* S  sequential: accumulated-history checkpoints and per-frame decoding of C3 / C5;
* K  key controls: correct, swapped, orthogonal decoys, random decoy pair, random key pairs, shuffle.

Statistics are pooled over seeds; the Holm families are those declared in the configuration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import stats as _st

from ..config import to_jsonable
from ..rng import RngStreams
from . import controls, decoders
from .exact import marginal, sequence_law, total_variation
from .experiments import EXPLORATORY_SEEDS, RESERVED_SEEDS
from .key_holocube import HolographicCodebook, KeyHoloCubeConfig, KeyHoloCubeDecoder
from .keys import BinaryKeys, make_keys
from .leakage import audit_key_decoder, run_audit
from .model import PhysicsConfig, make_program, program_constant, program_idle, program_random, program_switching, simulate
from .operations import bob_measurements, chip_instruments, source_state
from .stats import (auc_summary, decision_summary, holm, paired_comparison, rate_summary, roc_points, separation)
from .view import BobView, Protocol

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "qhkc_key_holocube_v1.json"
SECONDARY_MF = ("mf_delta[X]", "mf_delta[Y]", "mf_delta[Z]", "mf_energy")
QUICK = {"seeds": [5197],
         "physics": {"n_per_class": 16, "c0_series": 16, "configs": [{"family": "projective"},
                     {"family": "projective", "model": "register", "bob_eta": 0.3, "refresh": 0, "n_slots": 1024,
                      "n_per_class": 8}]},
         "sweep": {"dimensions": [512, 2048], "codebook_seeds": [1]},
         "sequential": {"frame_series": 4},
         "key_controls": {"random_key_seeds": [3001, 3002, 3003]},
         "exact": {"n_steps": 4, "families": ["projective", "rotation"], "models": [{"model": "pair_stream"}],
                   "orders": ["alice_first"], "extra": []},
         "statistics": {"n_boot": 200}}


# --------------------------------------------------------------------------- configuration
def _merge(base: dict, over: dict | None) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load_config(path: Path | None = None, quick: bool = False) -> dict:
    path = Path(path or DEFAULT_CONFIG)
    raw = path.read_bytes()
    cfg = json.loads(raw.decode("utf-8"))
    cfg["_source"] = {"path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                      "sha256": hashlib.sha256(raw).hexdigest(), "quick": bool(quick)}
    return _merge(cfg, QUICK) if quick else cfg


def kh_config(d: dict) -> KeyHoloCubeConfig:
    return KeyHoloCubeConfig(dimension=d["dimension"], codebook_seed=d.get("codebook_seed", 1),
                             response=d.get("response", "correlation"), codebook_kind=d.get("codebook_kind", "random"),
                             tie_tolerance=d.get("tie_tolerance", 0.0))


def physics_config(pc: dict) -> PhysicsConfig:
    kw = {k: pc[k] for k in ("model", "family", "source", "alpha", "werner_p", "bob_eta", "refresh", "order") if k in pc}
    return PhysicsConfig(**kw)


def config_tag(pc: dict) -> str:
    src = pc.get("source", "phi_plus") + (f"(a{pc['alpha']})" if "alpha" in pc else "")
    return f"{pc.get('model', 'pair_stream')}/{src}/{pc['family']}"


def provenance(cfg: dict) -> dict:
    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = git("status", "--porcelain")
    return {"experiment_id": cfg["experiment_id"], "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(status) if status is not None else None,
            "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "config": cfg["_source"], "command": " ".join(sys.argv)}


# --------------------------------------------------------------------------- Bob-only inputs
def blind(view: BobView) -> BobView:
    """What a decoder receives: Bob's slots, bases and outcomes; the synthetic flag is dropped."""
    return BobView(view.slot, view.basis, view.outcome, view.basis_catalog)


def prefix(view: BobView, n: int) -> BobView:
    return BobView(view.slot[:n], view.basis[:n], view.outcome[:n], view.basis_catalog)


def data_fingerprint(views) -> str:
    h = hashlib.sha256()
    for v in views:
        h.update(v.basis.tobytes() + v.outcome.tobytes())
    return h.hexdigest()[:16]


def mf_scores(views, protocol: Protocol, secondary: bool = True) -> dict:
    """The existing key matched filter (decoders.py), unchanged; decision 1 if Delta S > 0 (tie -> 0)."""
    s = decoders.score_series(views, protocol)
    d = s["mf_delta"]
    out = {"MF": {"delta": d, "symbol": (d > 0).astype(np.int8), "tie": d == 0,
                  "s0": np.array([decoders.chip_products(v, protocol, 0).mean() for v in views]),
                  "s1": np.array([decoders.chip_products(v, protocol, 1).mean() for v in views])}}
    if secondary:
        out.update({k: {"delta": s[k]} for k in SECONDARY_MF})
    return out


class DecoderBank:
    """Key-driven HoloCube decoders of the run, built from protocols and declared configurations before any
    data; decoders with equal (dimension, codebook seed, kind) share one codebook, so Bob's record R is
    computed once per codebook and read by every decoder of that codebook."""

    def __init__(self) -> None:
        self.codebooks: dict = {}
        self.decoders: dict[str, KeyHoloCubeDecoder] = {}

    def add(self, name: str, protocol: Protocol, config: KeyHoloCubeConfig) -> KeyHoloCubeDecoder:
        tag = (*config.codebook_tag(), len(protocol.bob_bases), protocol.frame_length)
        if tag not in self.codebooks:
            self.codebooks[tag] = HolographicCodebook(config, len(protocol.bob_bases), protocol.frame_length)
        self.decoders[name] = KeyHoloCubeDecoder(protocol, config, codebook=self.codebooks[tag])
        return self.decoders[name]

    def fingerprints(self) -> dict[str, str]:
        return {k: d.fingerprint() for k, d in self.decoders.items()}

    def score(self, views, names) -> dict:
        groups: dict = {}
        for n in names:
            groups.setdefault(self.decoders[n].codebook.tag, []).append(n)
        parts = {n: [] for n in names}
        for group in groups.values():
            first = self.decoders[group[0]]
            for i in range(0, len(views), 256):
                r, cnt = first.holograms(views[i:i + 256])
                for n in group:
                    parts[n].append(self.decoders[n].retrieve(r, cnt))
        return {n: {k: np.concatenate([p[k] for p in parts[n]]) for k in parts[n][0]} for n in names}


def summarize(res: dict, labels, roc_for=("MF", "KH")) -> dict:
    out = {}
    for name, r in res.items():
        m = {"auc": auc_summary(r["delta"], labels), "separation": separation(r["delta"], labels)}
        if "symbol" in r:
            m["decisions"] = decision_summary(r["symbol"], labels)
            m["ties"] = int(np.sum(r["tie"]))
        if name in roc_for:
            m["roc"] = roc_points(r["delta"], labels)
        out[name] = m
    return out


# --------------------------------------------------------------------------- runner
class KHExperiment:
    def __init__(self, cfg: dict, log=print) -> None:
        for s in cfg["seeds"]:
            if s in RESERVED_SEEDS or s not in EXPLORATORY_SEEDS:
                raise ValueError(f"seed {s}: QHKC uses its own exploratory seeds 5101-5199 only")
        self.cfg, self.log = cfg, log
        kc = cfg["keys"]
        self.keys = make_keys(kc["key_seed"], kc["key_length"])                 # before any data
        self.keys_fingerprint0 = self.keys.fingerprint()
        self.L = self.keys.length
        self.protocol = Protocol(self.keys, cfg["physics"]["n_slots"])
        self.bank = DecoderBank()
        self.kh_names = ["KH"]
        self.bank.add("KH", self.protocol, kh_config(cfg["decoder"]))
        self.sweep_names = []
        for d in cfg["sweep"]["dimensions"]:
            for c in cfg["sweep"]["codebook_seeds"]:
                name = f"KH_D{d}_c{c}"
                self.bank.add(name, self.protocol, kh_config({**cfg["sweep"], "dimension": d, "codebook_seed": c}))
                self.sweep_names.append(name)
        self.diag_names = []
        for d in cfg["diagnostics"]:
            self.bank.add(d["name"], self.protocol, kh_config(d))
            self.diag_names.append(d["name"])
        self.key_protocols = self._key_protocols()
        for name, p in self.key_protocols.items():
            if name != "correct":
                self.bank.add(f"KEY:{name}", p, kh_config(cfg["decoder"]))
        self.decoder_fingerprints0 = self.bank.fingerprints()

    # ------------------------------------------------------------------ keys
    def _key_protocols(self) -> dict[str, Protocol]:
        kc, n = self.cfg["key_controls"], self.protocol.n_slots
        k = self.keys
        out = {"correct": self.protocol,
               "swapped": Protocol(BinaryKeys(k.k1, k.k0, k.key_seed, (k.names[1], k.names[0])), n),
               "orthogonal_decoys": controls.decoy_protocol(self.protocol, kc["decoy_key_seed"]),
               "random_decoys": controls.decoy_protocol(self.protocol, kc["decoy_key_seed"], orthogonal=False)}
        self.random_key_names = []
        for s in kc["random_key_seeds"]:
            out[f"randkey_{s}"] = Protocol(make_keys(s, self.L, prefix="R"), n)
            self.random_key_names.append(f"randkey_{s}")
        return out

    def _kh_name(self, key_name: str) -> str:
        return "KH" if key_name == "correct" else f"KEY:{key_name}"

    # ------------------------------------------------------------------ a priori (no data)
    def a_priori(self) -> dict:
        """Codebook-exact efficiency of every key decoder relative to the matched filter, computed from
        the codebook and the keys only: w = t_1 - t_0 with t_k(beta, p) = Re <phi(beta, p), P_k>,
        v = kappa_1 - kappa_0; e = cos(w, v) (equal cell occupancy, iid +-1 noise)."""
        v = np.tile((self.keys.k1 - self.keys.k0).astype(float), (len(self.protocol.bob_bases), 1)).ravel()
        n, rho = self.protocol.n_slots, self.keys.cross_correlation()
        out = {}
        for name in [*self.kh_names, *self.sweep_names, *self.diag_names]:
            dec = self.bank.decoders[name]
            cb = dec.codebook
            # read-out direction of S_k: P_hat_k ("correlation", divided by |R|) or H_k = |H_k| P_hat_k ("inner")
            scale = dec.key_norms if dec.config.response == "inner" else np.ones(2)
            t = np.stack([scale[k] * np.stack([np.real(cb.position_atoms @ (cb.basis_atoms[b] * np.conj(dec.prototypes[k])))
                                               for b in range(cb.n_bases)]) for k in (0, 1)])
            w = (t[1] - t[0]).ravel()
            e = float(w @ v / (np.linalg.norm(w) * np.linalg.norm(v)))
            out[name] = {"config": dec.config.describe(), "efficiency": e,
                         "formula_e(D)": (1 + cb.n_bases * cb.frame_length / (2 * cb.dimension)) ** -0.5
                         if dec.config.codebook_kind == "random" else 1.0,
                         "predicted_auc": {str(x): float(_st.norm.cdf(e * x * math.sqrt(n * (1 - rho))))
                                           for x in self.cfg["positive"]["eps"]},
                         "predicted_accuracy": {str(x): float(_st.norm.cdf(e * x * math.sqrt(n * (1 - rho) / 2)))
                                                for x in self.cfg["positive"]["eps"]}}
        out["MF"] = {"efficiency": 1.0,
                     "predicted_auc": {str(x): float(_st.norm.cdf(x * math.sqrt(n * (1 - rho)))) for x in self.cfg["positive"]["eps"]},
                     "predicted_accuracy": {str(x): float(_st.norm.cdf(x * math.sqrt(n * (1 - rho) / 2)))
                                            for x in self.cfg["positive"]["eps"]}}
        return out

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, views, protocol, kh_names, secondary=True) -> tuple[dict, str]:
        """MF and the named key decoders on the SAME list of views (one fingerprint for all)."""
        fp = data_fingerprint(views)
        res = mf_scores(views, protocol, secondary)
        res.update(self.bank.score(views, kh_names))
        return res, fp

    def records(self, root: RngStreams, protocol, cfg, program_fn, n: int):
        return [simulate(protocol, program_fn(i, root.child(str(i))), cfg, root.child(str(i))) for i in range(n)]

    # ------------------------------------------------------------------ X: exact
    def exact(self) -> dict:
        ex = self.cfg["exact"]
        n_steps = ex["n_steps"]
        protocol = Protocol(self.keys, self.L)
        kh = {"KH": self.bank.decoders["KH"], "KH_random_decoys": self.bank.decoders["KEY:random_decoys"]}
        jobs = [({"family": f, **m}, o) for f in ex["families"] for m in ex["models"] for o in ex["orders"]]
        jobs += [(e, o) for e in ex["extra"] for o in ex["orders"]]
        out = []
        for pc, order in jobs:
            cfg = physics_config({**pc, "order": order})
            rho0 = source_state(cfg.source, cfg.alpha, cfg.werner_p)
            inst = chip_instruments(cfg.family, cfg.family_params)
            bob = bob_measurements(protocol.bob_bases, cfg.bob_eta)
            bases = np.arange(n_steps) % len(bob)
            refresh = 1 if cfg.model == "pair_stream" else cfg.refresh
            progs = {name: make_program(protocol, name, s).instrument_index()[:n_steps]
                     for name, s in (("C0", np.full(protocol.n_frames, -1)), ("C1", np.zeros(protocol.n_frames)),
                                     ("C2", np.ones(protocol.n_frames)))}
            progs["chip+"], progs["chip-"] = np.ones(n_steps, int), np.full(n_steps, 2)
            laws = {}
            for name, idx in progs.items():
                probs, _, b_lab = sequence_law(rho0, [inst[i] for i in idx], [bob[b] for b in bases], order=order,
                                               refresh=refresh)
                laws[name] = marginal(probs, b_lab)
            hist = sorted(set().union(*laws.values()))
            views = [BobView(np.arange(n_steps), bases, np.where(np.array(h) == 0, 1, -1), protocol.bob_bases) for h in hist]
            scores = {"MF": decoders.score_series(views, protocol)["mf_delta"]}
            for k, dec in kh.items():
                scores[k] = dec.decode_many(views)["delta"]
            row = {"config": config_tag(pc), "order": order, "histories": len(hist),
                   "bob_law_max_tv": max(total_variation(laws[a], laws[b]) for a in laws for b in laws)}
            for k, sc in scores.items():
                law = {}
                for name in laws:
                    m = {}
                    for h, s in zip(hist, np.round(sc, 12)):
                        m[s] = m.get(s, 0.0) + laws[name].get(h, 0.0)
                    law[name] = m
                row[f"{k}_output_law_max_tv"] = max(total_variation(law[a], law[b]) for a in law for b in law)
                p1 = [sum(laws[name].get(h, 0.0) for h, s in zip(hist, sc) if s > 0) for name in laws]
                row[f"{k}_p_symbol1_range"] = float(max(p1) - min(p1))
            out.append(row)
        keys = [k for k in out[0] if k.endswith("max_tv") or k.endswith("range")]
        return {"n_steps": n_steps, "rows": out, "max": {k: max(r[k] for r in out) for k in keys}}

    # ------------------------------------------------------------------ A: audit
    def audit_block(self) -> dict:
        p = Protocol(self.keys, self.cfg["physics"]["n_slots"])
        aud = {"pair_stream/projective": run_audit(p, PhysicsConfig(), lambda: RngStreams(self.cfg["seeds"][0]).child("KH-audit")),
               "register/projective": run_audit(Protocol(self.keys, 1024), PhysicsConfig(model="register", bob_eta=0.3),
                                                lambda: RngStreams(self.cfg["seeds"][0]).child("KH-audit-r"))}
        st = RngStreams(self.cfg["seeds"][0]).child("KH-audit-primary")
        rec = simulate(p, program_constant(p, 1), PhysicsConfig(), st.child("a"))
        others = [simulate(p, prog, PhysicsConfig(), st.child(str(i))).bob for i, prog in enumerate((program_idle(p), program_constant(p, 0)))]
        aud["primary_key_decoder"] = {"problems": audit_key_decoder(self.bank.decoders["KH"], rec, others)}
        aud["accumulation"] = self.accumulation_check(p, st)
        return aud

    def accumulation_check(self, protocol: Protocol, streams: RngStreams) -> dict:
        """Sequential use of the primary decoder: observe() frame by frame (one trial, reset only at the
        start) must give at every checkpoint exactly what a fresh decode of the prefix gives."""
        dec = self.bank.decoders["KH"]
        L, cps = self.L, set(self.cfg["sequential"]["checkpoint_frames"])
        worst, rows = 0.0, 0
        for i, prog in enumerate((program_constant(protocol, 0), program_constant(protocol, 1))):
            rec = simulate(protocol, prog, PhysicsConfig(), streams.child(f"acc{i}"))
            view = blind(controls.plant_signal(rec.bob, rec.hidden.program, 0.05, streams.child(f"acc{i}").get("synthetic_leak")))
            dec.reset()
            for f in range(protocol.n_frames):
                dec.observe(BobView(view.slot[f * L:(f + 1) * L], view.basis[f * L:(f + 1) * L],
                                    view.outcome[f * L:(f + 1) * L], view.basis_catalog))
                if f + 1 in cps:
                    acc = dec.result()
                    ref = self.bank.decoders["KH"].decode_many([prefix(view, (f + 1) * L)])
                    worst = max(worst, abs(acc["delta"] - ref["delta"][0]), abs(acc["s0"] - ref["s0"][0]))
                    rows += 1
            dec.reset()
        return {"checkpoints_compared": rows, "max_abs_difference": float(worst), "passed": worst < 1e-12}

    # ------------------------------------------------------------------ one seed
    def run_seed(self, seed: int) -> dict:
        cfg, L = self.cfg, self.L
        root = RngStreams(seed).child(cfg["experiment_id"])
        ph = cfg["physics"]
        out = {"physics": {}, "positive": {}, "sequential": {}, "frames": {}, "keys": {}, "fingerprints": {}}
        pooled = {"physics": {}, "c0": {}, "positive": {}, "sequential": {}, "frames": {}, "keys": {}, "marginals": {}}
        base = None
        for pc in ph["configs"]:
            tag = config_tag(pc)
            pcfg = physics_config(pc)
            protocol = Protocol(self.keys, pc.get("n_slots", ph["n_slots"]))
            n = pc.get("n_per_class", ph["n_per_class"])
            recs = {c: self.records(root.child("N").child(tag).child(f"class{c}"), protocol, pcfg,
                                    lambda i, s, c=c, protocol=protocol: program_constant(protocol, c), n) for c in (0, 1)}
            views = [blind(r.bob) for c in (0, 1) for r in recs[c]]
            labels = np.r_[np.zeros(n), np.ones(n)].astype(int)
            res, fp = self.evaluate(views, protocol, self.kh_names, secondary=False)
            out["physics"][tag] = {k: {"auc": float(_auc(v["delta"], labels)), "accuracy": float(np.mean(v["symbol"] == labels))}
                                   for k, v in res.items()}
            out["fingerprints"][f"N/{tag}"] = fp
            pooled["physics"][tag] = (res, labels)
            mar = np.zeros((2, len(protocol.bob_bases), 2))
            for c in (0, 1):
                for r in recs[c]:
                    for b in range(len(protocol.bob_bases)):
                        m = r.bob.basis == b
                        mar[c, b] += (np.sum(r.bob.outcome[m] == 1), np.sum(m))
            pooled["marginals"][tag] = mar
            if pc == ph["configs"][0]:
                base = (protocol, recs, labels)
                c0 = [blind(r.bob) for r in self.records(root.child("N").child(tag).child("C0"), protocol, pcfg,
                                                        lambda i, s: program_idle(protocol), ph["c0_series"])]
                r0, _ = self.evaluate(c0, protocol, self.kh_names, secondary=False)
                pooled["c0"] = {k: np.stack([np.bincount(r0[k]["symbol"], minlength=2),
                                             np.bincount(res[k]["symbol"][labels == 0], minlength=2),
                                             np.bincount(res[k]["symbol"][labels == 1], minlength=2)]) for k in r0}
        self.log(f"[seed {seed}] physics done")
        protocol, recs, labels = base
        kc = cfg["key_controls"]
        all_kh = [*self.kh_names, *self.sweep_names, *self.diag_names]
        for eps in cfg["positive"]["eps"]:
            rng = root.child("P").child(f"eps{eps}").get("synthetic_leak")
            views = [blind(controls.plant_signal(r.bob, r.hidden.program, eps, rng)) for c in (0, 1) for r in recs[c]]
            res, fp = self.evaluate(views, protocol, all_kh)
            out["positive"][str(eps)] = {k: float(_auc(v["delta"], labels)) for k, v in res.items()}
            out["fingerprints"][f"P/{eps}"] = fp
            pooled["positive"][eps] = (res, labels)
            if eps in cfg["sequential"]["eps"]:
                pooled["sequential"][eps] = {}
                for k in cfg["sequential"]["checkpoint_frames"]:
                    pv = [prefix(v, k * L) for v in views]
                    rk, _ = self.evaluate(pv, protocol, self.kh_names, secondary=False)
                    pooled["sequential"][eps][k] = (rk, labels)
            if eps in (0.0, kc["eps"]):
                kres = {}
                for name, kp in self.key_protocols.items():
                    kres[f"MF:{name}"] = mf_scores(views, kp, secondary=False)["MF"]
                kres.update({f"KH:{n.split(':', 1)[-1] if ':' in n else 'correct'}": v
                             for n, v in self.bank.score(views, [self._kh_name(k) for k in self.key_protocols]).items()})
                shuf = [controls.shuffle_within_frames(v, protocol, root.child("K").child(f"eps{eps}").get("permutation"))
                        for v in views]
                rs, _ = self.evaluate(shuf, protocol, self.kh_names, secondary=False)
                kres["MF:within_frame_shuffle"], kres["KH:within_frame_shuffle"] = rs["MF"], rs["KH"]
                pooled["keys"][eps] = (kres, labels)
        self.log(f"[seed {seed}] positive / sequential / keys done")
        fs = cfg["sequential"]
        fcfg = physics_config(cfg["positive"]["base_config"])
        for scen in fs["frame_scenarios"]:
            def prog(i, s, scen=scen):
                return program_switching(protocol) if scen == "C3" else program_random(protocol, s.get("alice_choice"))
            frecs = self.records(root.child("S").child(scen), protocol, fcfg, prog, fs["frame_series"])
            lab = np.concatenate([r.hidden.program.symbols for r in frecs]).astype(int)
            for eps in fs["frame_eps"]:
                rng = root.child("S").child(scen).child(f"eps{eps}").get("synthetic_leak")
                views = [blind(controls.plant_signal(r.bob, r.hidden.program, eps, rng)) for r in frecs]
                mf = [decoders.decode_frames(v, protocol) for v in views]
                khf = [self.bank.decoders["KH"].frames(v) for v in views]
                res = {"MF": {"delta": np.concatenate([m[0] for m in mf]), "symbol": np.concatenate([m[1] for m in mf])},
                       "KH": {"delta": np.concatenate([k["delta"] for k in khf]),
                              "symbol": np.concatenate([k["symbol"] for k in khf])}}
                for v in res.values():
                    v["tie"] = v["delta"] == 0
                pooled["frames"][(scen, eps)] = (res, lab)
        self.log(f"[seed {seed}] frames done")
        return {"summary": out, "pooled": pooled}

    # ------------------------------------------------------------------ pooled statistics
    def pool(self, seeds_out: dict) -> dict:
        cfg = self.cfg
        rng = RngStreams(cfg["seeds"][0]).child(cfg["experiment_id"]).child("statistics").get("permutation")
        nb = cfg["statistics"]["n_boot"]
        delta_eq = cfg["statistics"]["equivalence_delta_auc"]

        def cat(items):
            res0, _ = items[0]
            res = {k: {f: np.concatenate([it[0][k][f] for it in items]) for f in res0[k]} for k in res0}
            return res, np.concatenate([it[1] for it in items])

        seeds = list(seeds_out)
        out = {"physics": {}, "positive": {}, "comparison": {}, "sweep": {}, "sequential": {}, "frames": {}, "keys": {},
               "per_seed": {s: seeds_out[s]["summary"] for s in seeds}}
        # physics
        f1, f1d = [], []
        for tag in seeds_out[seeds[0]]["pooled"]["physics"]:
            res, y = cat([seeds_out[s]["pooled"]["physics"][tag] for s in seeds])
            out["physics"][tag] = summarize(res, y)
            for k in ("MF", "KH"):
                f1.append((f"{tag}/{k}", out["physics"][tag][k]["auc"]["p_two_sided"]))
                f1d.append((f"{tag}/{k}", out["physics"][tag][k]["decisions"]["fisher_p_independence"]))
        c0 = {}
        for k in seeds_out[seeds[0]]["pooled"]["c0"]:
            t = sum(seeds_out[s]["pooled"]["c0"][k] for s in seeds)
            chi, p = _chi2(t)
            c0[k] = {"rows": ["C0", "C1", "C2"], "counts_symbol0_symbol1": t.tolist(), "chi2": chi, "p": p,
                     "test": "Pearson chi-square, no continuity correction"}
            f1d.append((f"C0C1C2/{k}", p))
        out["physics_c0_decisions"] = c0
        mar = []
        for tag in seeds_out[seeds[0]]["pooled"]["marginals"]:
            m = sum(seeds_out[s]["pooled"]["marginals"][tag] for s in seeds)
            for b, basis in enumerate(self.protocol.bob_bases):
                table = np.array([[m[c, b, 0], m[c, b, 1] - m[c, b, 0]] for c in (0, 1)])
                mar.append((f"{tag}/{basis}", _chi2(table)[1], (m[:, b, 0] / m[:, b, 1]).tolist()))
        out["physics_marginals"] = [{"test": t, "p": p, "freq_plus1_C1_C2": f, "method": "Pearson chi-square 2x2, no correction"}
                                    for t, p, f in mar]
        out["holm"] = {"F1_physics_auc": _holm_table(f1, cfg["statistics"]["families"]["F1_physics_auc"]["alpha"]),
                       "F1_physics_decisions": _holm_table(f1d, cfg["statistics"]["families"]["F1_physics_decisions"]["alpha"]),
                       "F1_physics_marginals": _holm_table([(t, p) for t, p, _ in mar],
                                                           cfg["statistics"]["families"]["F1_physics_marginals"]["alpha"])}
        # positive control and comparison
        f2 = []
        for eps in cfg["positive"]["eps"]:
            res, y = cat([seeds_out[s]["pooled"]["positive"][eps] for s in seeds])
            out["positive"][str(eps)] = summarize(res, y)
            comp = paired_comparison(res["KH"]["delta"], res["MF"]["delta"], res["KH"]["symbol"], res["MF"]["symbol"], y,
                                     rng, nb, delta_eq)
            comp["per_seed_delta_auc"] = [seeds_out[s]["summary"]["positive"][str(eps)]["KH"]
                                          - seeds_out[s]["summary"]["positive"][str(eps)]["MF"] for s in seeds]
            out["comparison"][str(eps)] = comp
            if eps > 0:
                f2 += [(f"eps{eps}/delta_auc_delong", comp["delong_p"]), (f"eps{eps}/accuracy_mcnemar", comp["mcnemar"]["p"])]
            out["sweep"][str(eps)] = {}
            for name in [*self.sweep_names, *self.diag_names]:
                c = paired_comparison(res[name]["delta"], res["MF"]["delta"], res[name]["symbol"], res["MF"]["symbol"], y,
                                      rng, 0, delta_eq)
                c["max_abs_delta_s_diff_vs_MF"] = float(np.max(np.abs(res[name]["delta"] - res["MF"]["delta"])))
                out["sweep"][str(eps)][name] = c
        out["holm"]["F2_comparison"] = _holm_table(f2, cfg["statistics"]["families"]["F2_comparison"]["alpha"])
        det = {}
        for k in ["MF", "KH", *self.sweep_names, *self.diag_names, *SECONDARY_MF]:
            ps = [(str(e), out["positive"][str(e)][k]["auc"]["p_two_sided"]) for e in cfg["positive"]["eps"] if e > 0]
            det[k] = _holm_table(ps, 0.05)
        out["detection"] = det
        # sequential checkpoints
        for eps in cfg["sequential"]["eps"]:
            out["sequential"][str(eps)] = {}
            for k in cfg["sequential"]["checkpoint_frames"]:
                res, y = cat([seeds_out[s]["pooled"]["sequential"][eps][k] for s in seeds])
                row = {"n_obs": k * self.L}
                for name in ("MF", "KH"):
                    r = res[name]
                    row[name] = {"s0_mean": [float(r["s0"][y == c].mean()) for c in (0, 1)],
                                 "s1_mean": [float(r["s1"][y == c].mean()) for c in (0, 1)],
                                 "delta_mean": [float(r["delta"][y == c].mean()) for c in (0, 1)],
                                 "delta_sd": [float(r["delta"][y == c].std(ddof=1)) for c in (0, 1)],
                                 "accuracy": rate_summary(int(np.sum(r["symbol"] == y)), len(y)),
                                 "auc": auc_summary(r["delta"], y),
                                 "margin_quantiles": np.quantile(np.abs(r["delta"]), (0.05, 0.25, 0.5, 0.75, 0.95)).tolist()}
                row["comparison"] = paired_comparison(res["KH"]["delta"], res["MF"]["delta"], res["KH"]["symbol"],
                                                      res["MF"]["symbol"], y, rng, 0, delta_eq)
                out["sequential"][str(eps)][str(k)] = row
        # frames
        for (scen, eps) in seeds_out[seeds[0]]["pooled"]["frames"]:
            res, y = cat([seeds_out[s]["pooled"]["frames"][(scen, eps)] for s in seeds])
            out["frames"][f"{scen}/{eps}"] = {
                "MF": decision_summary(res["MF"]["symbol"], y), "KH": decision_summary(res["KH"]["symbol"], y),
                "ties": {k: int(np.sum(res[k]["tie"])) for k in res},
                "comparison": paired_comparison(res["KH"]["delta"], res["MF"]["delta"], res["KH"]["symbol"],
                                                res["MF"]["symbol"], y, rng, 0, delta_eq)}
        # key controls
        for eps in seeds_out[seeds[0]]["pooled"]["keys"]:
            res, y = cat([seeds_out[s]["pooled"]["keys"][eps] for s in seeds])
            rows = {k: {"auc": auc_summary(v["delta"], y), "accuracy": float(np.mean(v["symbol"] == y))} for k, v in res.items()}
            rand = self.random_key_names
            pred = {name: _crosstalk_auc(self.keys, self.key_protocols[name].keys, eps, self.protocol.n_slots)
                    for name in rand}
            varied = len(rand) > 2 and np.std([pred[n] for n in rand]) > 0     # eps = 0: every prediction is 1/2
            out["keys"][str(eps)] = {
                "controls": rows,
                "random_ensemble": {d: {"auc": [rows[f"{d}:{n}"]["auc"]["auc"] for n in rand],
                                        "mean": float(np.mean([rows[f"{d}:{n}"]["auc"]["auc"] for n in rand])),
                                        "sd": float(np.std([rows[f"{d}:{n}"]["auc"]["auc"] for n in rand], ddof=1))
                                        if len(rand) > 1 else None} for d in ("MF", "KH")},
                "random_predicted_auc_MF": [pred[n] for n in rand],
                "random_pred_obs_corr": {d: float(np.corrcoef([pred[n] for n in rand],
                                                              [rows[f"{d}:{n}"]["auc"]["auc"] for n in rand])[0, 1])
                                         if varied else None for d in ("MF", "KH")},
                "decoy_predicted_auc_MF": {"random_decoys": _crosstalk_auc(self.keys, self.key_protocols["random_decoys"].keys,
                                                                           eps, self.protocol.n_slots),
                                           "orthogonal_decoys": _crosstalk_auc(self.keys,
                                                                               self.key_protocols["orthogonal_decoys"].keys,
                                                                               eps, self.protocol.n_slots)},
                "swapped_exact": {d: bool(np.allclose(res[f"{d}:swapped"]["delta"], -res[f"{d}:correct"]["delta"],
                                                      rtol=0, atol=1e-12)) for d in ("MF", "KH")}}
        return out

    # ------------------------------------------------------------------ all
    def run(self) -> dict:
        t0 = time.perf_counter()
        res = {"status": self.cfg["status"], "provenance": provenance(self.cfg), "config": self.cfg,
               "keys": self.keys.describe(), "decoders": {k: d.config.describe() for k, d in self.bank.decoders.items()}}
        res["a_priori"] = self.a_priori()                              # before any data
        self.log("a priori efficiencies: " + ", ".join(f"{k} {v['efficiency']:.4f}" for k, v in res["a_priori"].items()))
        res["A_audit"] = self.audit_block()
        self.log("audit done")
        res["X_exact"] = self.exact()
        self.log(f"exact done: {res['X_exact']['max']}")
        seeds_out = {}
        for s in self.cfg["seeds"]:
            t = time.perf_counter()
            seeds_out[s] = self.run_seed(s)
            self.log(f"seed {s}: {time.perf_counter() - t:.0f} s")
        res["pooled"] = self.pool(seeds_out)
        res["integrity"] = {
            "keys_unchanged": self.keys.fingerprint() == self.keys_fingerprint0,
            "keys_rederived_equal": make_keys(self.cfg["keys"]["key_seed"], self.L).fingerprint() == self.keys_fingerprint0,
            "decoder_memories_unchanged": self.bank.fingerprints() == self.decoder_fingerprints0,
            "same_data_fingerprint_for_all_decoders": "each evaluation computes one fingerprint and passes one list "
                                                      "of views to every decoder (see per_seed fingerprints)"}
        res["runtime_seconds"] = time.perf_counter() - t0
        return res


# --------------------------------------------------------------------------- helpers
def _auc(scores, labels) -> float:
    return auc_summary(scores, labels)["auc"]


def _chi2(table) -> tuple[float, float]:
    """Pearson chi-square of independence (no continuity correction); a table with an empty row or
    column carries no evidence of dependence and is recorded as (0, 1)."""
    t = np.asarray(table, dtype=float)
    if (t.sum(axis=0) == 0).any() or (t.sum(axis=1) == 0).any():
        return 0.0, 1.0
    chi = _st.chi2_contingency(t, correction=False)
    return float(chi[0]), float(chi[1])


def _holm_table(entries, alpha: float) -> dict:
    if not entries:
        return {"alpha": alpha, "tests": 0, "rows": [], "rejected": [], "min_p_holm": float("nan")}
    adj = holm([p for _, p in entries])
    rows = [{"test": t, "p": float(p), "p_holm": float(a)} for (t, p), a in zip(entries, adj)]
    return {"alpha": alpha, "tests": len(rows), "rows": rows, "rejected": [r["test"] for r in rows if r["p_holm"] < alpha],
            "min_p_holm": float(min(adj))}


def _crosstalk_auc(keys: BinaryKeys, decoy: BinaryKeys, eps: float, n: int) -> float:
    """Predicted MF AUC with decoy keys D on data planted with eps (cross-talk <K_s, D_k>)."""
    rho = lambda u, v: float(np.mean(u.astype(float) * v))                                    # noqa: E731
    shift = eps * ((rho(keys.k1, decoy.k1) - rho(keys.k1, decoy.k0)) - (rho(keys.k0, decoy.k1) - rho(keys.k0, decoy.k0)))
    sigma = math.sqrt(2 * (1 - rho(decoy.k0, decoy.k1)) / n)
    return float(_st.norm.cdf(shift / (sigma * math.sqrt(2))))


def save(res: dict, out_dir: Path, overwrite: bool = False) -> dict:
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"{out_dir} exists: previous results are never overwritten silently (use --overwrite)")
    out_dir.mkdir(parents=True, exist_ok=True)
    js = out_dir / "kh_results.json"
    js.write_text(json.dumps(to_jsonable(res), indent=1, allow_nan=True), encoding="utf-8", newline="\n")
    md = out_dir / "kh_report.md"
    md.write_text(report_markdown(res), encoding="utf-8", newline="\n")
    return {"results": js, "report": md}


def _ci(a) -> str:
    return f"[{a[0]:.3f}, {a[1]:.3f}]"


def report_markdown(res: dict) -> str:
    pv, cfg, po = res["provenance"], res["config"], res["pooled"]
    n_seeds = len(cfg["seeds"])
    L = [f"# {pv['experiment_id']}: key-driven HoloCube vs matched filter - exploratory, NOT confirmatory", "",
         f"branch `{pv['git_branch']}`, commit `{pv['git_commit']}` (dirty: {pv['git_dirty']}); config `{pv['config']['path']}` "
         f"sha256 `{pv['config']['sha256'][:16]}`; seeds {cfg['seeds']}; python {pv['python']}, numpy {pv['numpy']}, "
         f"scipy {pv['scipy']}; runtime {res['runtime_seconds']:.0f} s", "",
         f"keys: L = {res['keys']['length']}, key_seed {res['keys']['key_seed']}, <K0,K1> = {res['keys']['cross_correlation']:+.4f}, "
         f"sha256 {res['keys']['sha256'][:16]}", ""]
    L += ["## A priori (codebook and keys only, before any data)", "", "| decoder | D | codebook | response | e (codebook-exact) | e(D) formula |",
          "|---|---|---|---|---|---|"]
    for k, v in res["a_priori"].items():
        if k == "MF":
            continue
        c = v["config"]
        L.append(f"| {k} | {c['dimension']} | {c['codebook_kind']} s{c['codebook_seed']} | {c['response']} | {v['efficiency']:.4f} | "
                 f"{v['formula_e(D)']:.4f} |")
    a = res["A_audit"]
    L += ["", "## A. Audit", "", f"leakage audit pair_stream: {a['pair_stream/projective']['passed']}; register: "
          f"{a['register/projective']['passed']}; primary key decoder problems: {a['primary_key_decoder']['problems'] or 'none'}; "
          f"sequential accumulation (observe frame by frame vs fresh prefix decode): {a['accumulation']}; "
          f"integrity: {res['integrity']}", ""]
    x = res["X_exact"]
    L += ["## X. Exact decoder-output laws (standard model)", "", f"{len(x['rows'])} configurations, {x['n_steps']} slots: "
          + "; ".join(f"max {k} = {v:.1e}" for k, v in x["max"].items()), ""]
    L += [f"## N. Standard quantum model, C1 vs C2 (pooled over {n_seeds} seeds)", "",
          "| configuration | n | AUC MF [95 %] | AUC KH [95 %] | accuracy MF | accuracy KH | Fisher p MF | Fisher p KH |",
          "|---|---|---|---|---|---|---|---|"]
    for tag, r in po["physics"].items():
        m, k = r["MF"], r["KH"]
        L.append(f"| {tag} | {m['auc']['n']} | {m['auc']['auc']:.3f} {_ci(m['auc']['ci95'])} | {k['auc']['auc']:.3f} "
                 f"{_ci(k['auc']['ci95'])} | {m['decisions']['accuracy']['rate']:.3f} | {k['decisions']['accuracy']['rate']:.3f} | "
                 f"{m['decisions']['fisher_p_independence']:.3f} | {k['decisions']['fisher_p_independence']:.3f} |")
    for fam, t in po["holm"].items():
        L.append(f"\n{fam}: {t['tests']} tests, alpha {t['alpha']}, rejected: {t['rejected'] or 'none'}, min p_Holm {t['min_p_holm']:.3f}")
    L += ["", "C0 / C1 / C2 decisions (counts symbol 0, symbol 1): "
          + "; ".join(f"{k}: {v['counts_symbol0_symbol1']} (chi2 p {v['p']:.3f})" for k, v in po["physics_c0_decisions"].items()), ""]
    ap = res["a_priori"]
    L += [f"## P. Synthetic positive control (pooled over {n_seeds} seeds; identical planted data for every decoder)", "",
          "| eps | decoder | AUC [95 %] | predicted AUC | accuracy [95 %] | predicted accuracy | BER | FPR | FNR | d' | ties |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for eps, r in po["positive"].items():
        for k in ("MF", "KH"):
            m = r[k]
            d = m["decisions"]
            L.append(f"| {eps} | {k} | {m['auc']['auc']:.4f} {_ci(m['auc']['ci95'])} | {ap[k]['predicted_auc'][eps]:.4f} | "
                     f"{d['accuracy']['rate']:.4f} {_ci(d['accuracy']['ci95'])} | {ap[k]['predicted_accuracy'][eps]:.4f} | "
                     f"{d['bit_error_rate']:.4f} | {d['fpr']['rate']:.3f} | {d['fnr']['rate']:.3f} | {m['separation']['d_prime']:.3f} | "
                     f"{m['ties']} |")
    L += ["", "### Paired comparison KH (primary) - MF", "",
          "| eps | Delta AUC | DeLong 95 % | bootstrap 95 % | DeLong p | TOST +-0.01 | Delta accuracy | McNemar (KH only / MF only) | McNemar p | agreement | score corr |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for eps, c in po["comparison"].items():
        L.append(f"| {eps} | {c['delta_auc']:+.4f} | {_ci(c['delta_auc_ci95'])} | {_ci(c['bootstrap_ci95'])} | {c['delong_p']:.3g} | "
                 f"{c['equivalent']} | {c['delta_accuracy']:+.4f} | {c['mcnemar']['only_a_correct']} / {c['mcnemar']['only_b_correct']} | "
                 f"{c['mcnemar']['p']:.3g} | {c['agreement']:.4f} | {c['score_correlation']:.4f} |")
    t = po["holm"]["F2_comparison"]
    L += ["", f"F2_comparison (Holm, alpha {t['alpha']}): rejected {t['rejected'] or 'none'}; rows: "
          + "; ".join(f"{r['test']} p {r['p']:.3g} / p_Holm {r['p_holm']:.3g}" for r in t["rows"]), ""]
    eps_list = list(po["sweep"])
    L += ["### Sweep and diagnostics (Delta AUC vs MF, DeLong 95 %)", "", "| decoder | e a priori | " + " | ".join(f"eps {e}" for e in eps_list)
          + " | max abs(Delta S - Delta S_MF) at eps 0.05 | agreement with MF at eps 0.05 |", "|---|---|" + "---|" * len(eps_list) + "---|---|"]
    for name in po["sweep"][eps_list[0]]:
        cells = [f"{po['sweep'][e][name]['delta_auc']:+.4f} {_ci(po['sweep'][e][name]['delta_auc_ci95'])}" for e in eps_list]
        last = po["sweep"].get("0.05", po["sweep"][eps_list[-1]])[name]
        L.append(f"| {name} | {ap[name]['efficiency']:.4f} | " + " | ".join(cells) + f" | {last['max_abs_delta_s_diff_vs_MF']:.2e} | "
                 f"{last['agreement']:.4f} |")
    L += ["", "### Per-seed AUC (MF / KH)", "", "| seed | " + " | ".join(f"eps {e}" for e in eps_list) + " |", "|---|" + "---|" * len(eps_list)]
    for s, r in po["per_seed"].items():
        L.append(f"| {s} | " + " | ".join(f"{r['positive'][e]['MF']:.3f} / {r['positive'][e]['KH']:.3f}" for e in eps_list) + " |")
    L += ["", "## S. Sequential decoding", "", "### Checkpoints (accumulated history; accuracy MF / KH; AUC MF / KH; mean Delta S class 0 / 1 KH)", "",
          "| eps | frames | n | accuracy MF | accuracy KH | AUC MF | AUC KH | Delta S KH (class 0 / 1) | McNemar p |", "|---|---|---|---|---|---|---|---|---|"]
    for eps, rows in po["sequential"].items():
        for k, r in rows.items():
            L.append(f"| {eps} | {k} | {r['n_obs']} | {r['MF']['accuracy']['rate']:.3f} | {r['KH']['accuracy']['rate']:.3f} | "
                     f"{r['MF']['auc']['auc']:.3f} | {r['KH']['auc']['auc']:.3f} | {r['KH']['delta_mean'][0]:+.4f} / "
                     f"{r['KH']['delta_mean'][1]:+.4f} | {r['comparison']['mcnemar']['p']:.3g} |")
    L += ["", "### Per-frame decoding (C3 / C5)", "", "| scenario / eps | frames | BER MF [95 %] | BER KH | ties MF / KH | McNemar p | agreement |",
          "|---|---|---|---|---|---|---|"]
    for k, r in po["frames"].items():
        L.append(f"| {k} | {r['MF']['n']} | {r['MF']['bit_error_rate']:.4f} {_ci([1 - r['MF']['accuracy']['ci95'][1], 1 - r['MF']['accuracy']['ci95'][0]])} | "
                 f"{r['KH']['bit_error_rate']:.4f} | {r['ties']['MF']} / {r['ties']['KH']} | {r['comparison']['mcnemar']['p']:.3g} | "
                 f"{r['comparison']['agreement']:.4f} |")
    L += ["", "## K. Key controls (pooled)", ""]
    for eps, r in po["keys"].items():
        L += [f"### eps = {eps}", "", "| control | AUC MF | AUC KH |", "|---|---|---|"]
        for c in ("correct", "swapped", "orthogonal_decoys", "random_decoys", "within_frame_shuffle"):
            L.append(f"| {c} | {r['controls'][f'MF:{c}']['auc']['auc']:.4f} | {r['controls'][f'KH:{c}']['auc']['auc']:.4f} |")
        e = r["random_ensemble"]
        L += ["", f"random key pairs ({len(e['MF']['auc'])}): AUC MF mean {e['MF']['mean']:.4f} (SD {e['MF']['sd']}), "
              f"KH mean {e['KH']['mean']:.4f} (SD {e['KH']['sd']}); corr(predicted cross-talk AUC, observed): {r['random_pred_obs_corr']}; "
              f"decoy predicted MF AUC {r['decoy_predicted_auc_MF']}; swapped keys give exactly -Delta S: {r['swapped_exact']}", ""]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m holo_quant.qhkc.key_holocube_experiment", description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    ap.add_argument("--quick", action="store_true", help="tiny development run (not a result)")
    ap.add_argument("--overwrite", action="store_true", help="allow writing into an existing non-empty output directory")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.quick)
    res = KHExperiment(cfg).run()
    name = cfg["output_dir_name"] + ("_quick" if args.quick else "")
    for k, p in save(res, args.out / name, args.overwrite).items():
        print(f"{k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
