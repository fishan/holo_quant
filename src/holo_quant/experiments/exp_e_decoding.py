"""Experiment E — preregistered decoding of Alice's choice from Bob's data (stage 4).

For every contrast (two conditions of Alice, or two sources) a CALIBRATION series and an
independent TEST series are generated; Bob's windows of both are turned into ``WindowSet``s
(encoded vectors, counts, classical statistics — Bob's data only). Decoders are fitted on the
calibration windows with their known labels, then score the test windows; the scores are
written to disk, and only after that are the test labels read from the hidden ground truth and
the scores evaluated (``_evaluate`` is the only place that touches them).

Families (``preregistration.yaml``):

* E0  stored stage-1 datasets: pipeline-leak test (structural null, LocalEngine);
* E1  main hypothesis: unconditional decoding of Alice's local operation / measurement basis;
* E2  positive controls: synthetic marginal and correlation leaks, sensitivity eps_min(N);
* E3  noise: conditional data (Alice's outcomes needed) vs unconditional data;
* E4  classical control: LHV source, and quantum-vs-LHV source discrimination.
"""
from __future__ import annotations

import math
import platform
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .. import __version__
from ..analysis.decoders import WindowSet, build_decoders, cube_score_name, fit_and_score
from ..analysis.evaluation import DecoderEvaluation, evaluate_all, holm_table, train_permutation_null
from ..analysis.report import write_report
from ..analysis.sensitivity import (
    auc_from_dprime,
    conditional_dprime,
    correlation_leak_dprime,
    fit_slope,
    marginal_leak_dprime,
    min_detectable_effect,
)
from ..analysis.windows import conditional_observation, window_labels
from ..classical.lhv import BlochVectorLHV
from ..config import EncoderConfig, HolographicConfig, NoiseConfig, SideNoise, to_jsonable
from ..data.schemas import PairBatch
from ..data.storage import BOB_FILE, TRUTH_FILE, load_bob_observation, load_ground_truth, save_arrays, save_batch, write_json
from ..encoding.pipeline import load_encoded
from ..encoding.vector_encoder import QuantumVectorEncoder
from ..encoding.windows import window_arrays_from_observation
from ..quantum import theory
from ..quantum.bases import MeasurementBasis
from ..quantum.engine import make_engine
from ..quantum.gates import FIXED_GATES, UnitarySpec
from ..quantum.schedule import AliceCondition, build_schedule
from ..quantum.sources import BellSource
from ..rng import RngStreams
from .controls import SyntheticCorrelationLeak, SyntheticLeakSource
from .exp_c_noise import bob_noise
from .preregistration import Preregistration

NAME = "E_decoding"


# --------------------------------------------------------------------------- helpers
def alice_condition(name: str, theta: float) -> AliceCondition:
    """Condition from its short name: I, X, Y, Z, H, RX, RY, RZ, M_X, M_Y, M_Z, CHSH_A0, CHSH_A1."""
    if name.startswith("M_"):
        return AliceCondition(name, basis=MeasurementBasis.preset(name[2:]))
    if name.startswith("CHSH_A"):
        (a0, a1), _ = theory.chsh_settings()
        return {"CHSH_A0": a0, "CHSH_A1": a1}[name]
    if name == "I":
        return AliceCondition("I")
    if name in FIXED_GATES:
        return AliceCondition(name, UnitarySpec(name))
    if name in ("RX", "RY", "RZ"):
        spec = UnitarySpec(name, theta)
        return AliceCondition(spec.label, spec)
    raise ValueError(f"unknown Alice condition {name!r}")


def contrast_key(pair: Sequence[str]) -> str:
    return "_vs_".join(re.sub(r"[^A-Za-z0-9_]", "", p) for p in pair)


def resolve_label(names: Sequence[str], short: str) -> int:
    """Index of a condition in a stored label catalog ('RX' matches 'RX(1.047198)')."""
    hits = [i for i, n in enumerate(names) if n == short or n.startswith(short + "(")]
    if len(hits) != 1:
        raise ValueError(f"condition {short!r} not found unambiguously in {names}")
    return hits[0]


@dataclass
class ContrastResult:
    family: str
    key: str
    meta: dict
    evaluations: dict[str, DecoderEvaluation]
    n_train: tuple[int, int]
    runtime_s: float
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"family": self.family, "key": self.key, "meta": self.meta, "n_train": list(self.n_train),
                "runtime_s": self.runtime_s, "evaluations": {k: v.to_dict() for k, v in self.evaluations.items()},
                **self.extra}


@dataclass
class Split:
    """Training windows with labels, test windows, and the DEFERRED test labels."""

    train: WindowSet
    train_labels: np.ndarray
    test: WindowSet
    test_labels: Callable[[], np.ndarray]   # read only after the scores are fixed


# --------------------------------------------------------------------------- experiment
class DecodingExperiment:
    name = NAME

    def __init__(self, prereg: Preregistration, *, output_root: Path | str = "datasets", save: bool = True,
                 families: Sequence[str] | None = None, log: Callable[[str], None] | None = print) -> None:
        self.prereg = prereg
        self.p = prereg.data
        self.output_root = Path(output_root)
        self.save = save
        self.families = tuple(families) if families else tuple(self.p["families"])
        unknown = set(self.families) - set(self.p["families"])
        if unknown:
            raise ValueError(f"families {sorted(unknown)} are not in the preregistration")
        self.log = log or (lambda _msg: None)
        d, e = self.p["data"], self.p["encoder"]
        self.W = int(d["window_size"])
        self.theta = float(d["rotation_theta"])
        self.bob_bases = tuple(MeasurementBasis.preset(b) for b in d["bob_bases"])
        self.encoder = QuantumVectorEncoder(EncoderConfig.preset(
            e["preset"], dimension=int(e["dimension"]), window_size=self.W, bob_bases=tuple(d["bob_bases"]),
            codebook_seed=int(e["codebook_seed"]), dtype=e["dtype"]))
        self.stats = self.p["statistics"]
        self.alpha = float(self.stats["alpha"])
        primary = self.p["decoders"]["primary"]
        self.primary = cube_score_name(primary["backend"], primary["response"])
        self.primary_config = HolographicConfig(backend=primary["backend"], response=primary["response"], **self.p["holographic"])
        self.stat_rng = RngStreams(int(self.p["seeds"]["statistics"])).child(NAME).get("permutation")
        self.results: list[ContrastResult] = []
        self.extras: dict[str, dict] = {}

    # ------------------------------------------------------------------ infrastructure
    @property
    def run_id(self) -> str:
        tag = "" if self.prereg.confirmatory else "explor_"
        return f"{NAME}_{tag}s{self.p['seeds']['main']}_{self.prereg.sha256[:8]}"

    @property
    def raw_dir(self) -> Path:
        return self.output_root / "raw" / self.run_id

    @property
    def results_dir(self) -> Path:
        return self.output_root / "results" / self.run_id

    def streams(self, family: str, key: str, part: str, seed: int | None = None) -> RngStreams:
        seed = int(self.p["seeds"]["main"]) if seed is None else int(seed)
        return RngStreams(seed).child(NAME).child(family).child(key).child(part)

    def bell(self) -> BellSource:
        return BellSource(self.p["data"]["bell_state"])

    def engine(self, noise: NoiseConfig | None = None):
        return make_engine(self.p["data"]["engine"], self.bell(), noise or NoiseConfig())

    def n_train(self) -> int:
        return int(self.p["data"]["n_train_per_class"])

    def n_test(self) -> int:
        return int(self.p["data"]["n_test_per_class"])

    def decoders(self, section: dict) -> list:
        primary = self.p["decoders"]["primary"]
        return build_decoders(
            backends=section["cube_backends"], responses=section["cube_responses"],
            baselines=self.p["decoders"]["baselines"], holographic=self.p["holographic"],
            presets=section.get("ablation_presets", ()), preset_backend=primary["backend"],
            preset_responses=(primary["response"],))

    def _save_batch(self, batch: PairBatch, family: str, key: str, part: str) -> None:
        if self.save:
            save_batch(batch, self.raw_dir / family / key / part, include_diagnostics=False)

    def blocks_batch(self, source, conditions, n_per_class: int, streams: RngStreams) -> PairBatch:
        sched = build_schedule(self.W * n_per_class * len(conditions), conditions, self.bob_bases, streams,
                               design="blocks", block_size=self.W, balanced=True)
        return source.generate(sched, streams, series_id="/".join(streams.path))

    def block_split(self, source, conditions, family: str, key: str, seed: int | None = None) -> Split:
        """Calibration and test series in the message-block design; labels = Alice's condition."""
        batches = {}
        for part, n in (("train", self.n_train()), ("test", self.n_test())):
            batches[part] = self.blocks_batch(source, conditions, n, self.streams(family, key, part, seed))
            self._save_batch(batches[part], family, key if seed is None else f"{key}__replication", part)
        train = WindowSet.from_observation(batches["train"].bob, self.encoder)
        test = WindowSet.from_observation(batches["test"].bob, self.encoder)
        y_train = window_labels(batches["train"].truth, train.window_ids, self.W)
        if np.any(y_train < 0):
            raise RuntimeError("training windows mix Alice's conditions")
        truth = batches["test"].truth
        return Split(train, y_train, test, lambda: window_labels(truth, test.window_ids, self.W))

    def pooled_split(self, make_windows: Callable[[str, int, int], WindowSet], family: str, key: str) -> Split:
        """Classes from separate pools (conditional windows, or two different sources).

        ``make_windows(part, cls, n)`` returns n windows of class ``cls``. The test windows of
        both classes are shuffled together; their labels stay in the closure until evaluation.
        """
        sets = {}
        for part, n in (("train", self.n_train()), ("test", self.n_test())):
            sets[part] = [make_windows(part, cls, n) for cls in (0, 1)]
        train = WindowSet.concat(sets["train"])
        y_train = np.repeat([0, 1], [len(s) for s in sets["train"]])
        test_all = WindowSet.concat(sets["test"])
        y_all = np.repeat([0, 1], [len(s) for s in sets["test"]])
        order = self.streams(family, key, "order").get("split").permutation(len(test_all))
        y_test = y_all[order]
        return Split(train, y_train, test_all.take(order), lambda: y_test)

    # ------------------------------------------------------------------ one contrast
    def run_contrast(self, family: str, key: str, split: Split, decoders: list, meta: dict,
                     extra_fn: Callable[[Split, dict], dict] | None = None) -> ContrastResult:
        t0 = time.perf_counter()
        scores = fit_and_score(decoders, split.train, split.train_labels, split.test)
        names = list(scores)
        if self.save:  # scores are fixed on disk BEFORE the test labels are read
            save_arrays(self.results_dir / "scores" / family / f"{key}.npz", {
                "score_names": np.array(names, dtype=np.str_),
                "scores": np.stack([scores[n] for n in names]),
                "window_ids": split.test.window_ids,
            })
        labels = np.asarray(split.test_labels()).astype(int)
        if np.any(labels < 0):
            raise RuntimeError("test windows mix Alice's conditions")
        if self.save:
            save_arrays(self.results_dir / "labels" / family / f"{key}.npz", {"labels": labels})
        evaluations = evaluate_all(scores, labels, self.stat_rng, n_perm=int(self.stats["n_permutations"]),
                                   window_size=self.W, equivalence_delta=float(self.stats["equivalence_delta_auc"]),
                                   equivalence_alpha=float(self.stats["equivalence_alpha"]))
        extra = extra_fn(split, {"labels": labels}) if extra_fn else {}
        res = ContrastResult(family, key, meta, evaluations,
                             (int((split.train_labels == 0).sum()), int((split.train_labels == 1).sum())),
                             time.perf_counter() - t0, extra)
        self.results.append(res)
        shown = self.primary if self.primary in evaluations else next(iter(evaluations))
        ev = evaluations[shown]
        self.log(f"  [{family}] {key}: AUC({shown}) = {ev.auc:.4f} +- {ev.auc_se:.4f}, "
                 f"p_perm = {ev.p_perm:.3g}  ({res.runtime_s:.1f} s)")
        return res

    def train_permutation_extra(self, n_perm: int) -> Callable[[Split, dict], dict]:
        def extra(split: Split, info: dict) -> dict:
            null = train_permutation_null(lambda: build_decoders(backends=(self.primary_config.backend,),
                                                                 responses=(self.primary_config.response,),
                                                                 baselines=(), holographic=self.p["holographic"])[0],
                                          self.primary, split.train, split.train_labels, split.test, info["labels"],
                                          self.stat_rng, n_perm)
            return {"train_permutation_control": {k: v for k, v in null.items()}}
        return extra

    # ------------------------------------------------------------------ families
    def run_e0(self, section: dict) -> None:
        fam = "E0_stored"
        decoders = self.decoders(section)
        for ds in section["datasets"]:
            run, series = ds["run"], ds["series"]
            raw = self.output_root / "raw" / run / series
            encoded = load_encoded(self.output_root / "encoded" / run / series)
            if encoded.encoder_hash != self.encoder.encoder_hash:
                raise RuntimeError(f"{run}/{series} was encoded with {encoded.encoder_hash}, "
                                   f"the preregistration requires {self.encoder.encoder_hash}")
            wa = window_arrays_from_observation(load_bob_observation(raw / BOB_FILE), self.W, self.encoder.catalog)
            windows = WindowSet.from_parts(encoded, wa, len(self.encoder.catalog))
            truth = load_ground_truth(raw / TRUTH_FILE)      # hidden labels (contrast selection, training)
            labels_all = window_labels(truth, windows.window_ids, self.W)
            for pair in ds["contrasts"]:
                key = f"{run}__{contrast_key(pair)}"
                idx = [resolve_label(truth.label_names, c) for c in pair]
                rng = RngStreams(int(self.p["seeds"]["split"])).child(NAME).child(fam).child(key).get("split")
                tr, te, y_tr, y_te = [], [], [], []
                for cls, lab in enumerate(idx):
                    members = rng.permutation(np.flatnonzero(labels_all == lab))
                    cut = int(round(len(members) * float(section["train_fraction"])))
                    tr.append(members[:cut]); te.append(members[cut:])
                    y_tr.append(np.full(cut, cls)); y_te.append(np.full(len(members) - cut, cls))
                order = rng.permutation(sum(len(t) for t in te))
                test_idx, y_test = np.concatenate(te)[order], np.concatenate(y_te)[order]
                split = Split(windows.take(np.concatenate(tr)), np.concatenate(y_tr), windows.take(test_idx), lambda y=y_test: y)
                meta = {"run": run, "series": series, "conditions": [truth.label_names[i] for i in idx], "engine": "stored"}
                self.run_contrast(fam, key, split, decoders, meta)

    def run_e1(self, section: dict) -> None:
        fam = "E1_unconditional"
        decoders = self.decoders(section)
        control = list(section.get("train_permutation_control") or [])
        for pair in section["contrasts"]:
            key = contrast_key(pair)
            conds = tuple(alice_condition(c, self.theta) for c in pair)
            split = self.block_split(self.engine(), conds, fam, key)
            extra = self.train_permutation_extra(int(self.stats["n_train_permutations"])) if list(pair) == control else None
            meta = {"conditions": [c.name for c in conds], "engine": self.p["data"]["engine"], "conditional": False}
            self.run_contrast(fam, key, split, decoders, meta, extra)

    def replicate_e1(self, section: dict, rejected: list[str]) -> dict:
        """Preregistered replication of rejected E1 contrasts with the replication seed."""
        out = {}
        decoders = self.decoders(section)
        for pair in section["contrasts"]:
            key = contrast_key(pair)
            if key not in rejected:
                continue
            conds = tuple(alice_condition(c, self.theta) for c in pair)
            split = self.block_split(self.engine(), conds, "E1_replication", key, seed=int(self.p["seeds"]["replication"]))
            res = self.run_contrast("E1_replication", key, split, decoders, {"conditions": [c.name for c in conds], "replication_of": key})
            out[key] = res
        return out

    def run_e2(self, section: dict) -> None:
        fam = "E2_positive_controls"
        decoders = self.decoders(section)
        conds = (alice_condition("I", self.theta), alice_condition("X", self.theta))
        control = section.get("train_permutation_control") or {}
        points = [("marginal", e) for e in section["marginal_leak_eps"]] + [("correlation", q) for q in section["correlation_leak_q"]]
        for kind, effect in points:
            if kind == "marginal":
                source = SyntheticLeakSource.alternating(self.engine(), float(effect), 2)
                theory_auc = float(auc_from_dprime(marginal_leak_dprime(effect, self.W)))
            else:
                source = SyntheticCorrelationLeak.alternating(self.engine(), float(effect), 2)
                theory_auc = float(auc_from_dprime(correlation_leak_dprime(effect, self.W)))
            key = f"{kind}_{effect:g}"
            split = self.block_split(source, conds, fam, key)
            is_control = control.get("kind") == kind and math.isclose(float(control.get("effect", -1)), float(effect))
            extra = self.train_permutation_extra(int(self.stats["n_train_permutations"])) if is_control else None
            meta = {"leak": kind, "effect": float(effect), "theory_auc_optimal": theory_auc, "conditions": ["I", "X"]}
            self.run_contrast(fam, key, split, decoders, meta, extra)

    def run_e3(self, section: dict) -> None:
        fam = "E3_noise"
        decoders = self.decoders(section)
        cond = section["conditional"]
        alice = alice_condition(cond["alice"], self.theta)
        for p in cond["p"]:
            noise = NoiseConfig(bob=SideNoise(**{cond["noise"]: float(p)}))
            engine = self.engine(noise)
            key = f"conditional_{cond['noise']}_{p:g}"
            cache: dict[str, PairBatch] = {}

            def make(part: str, cls: int, n: int, engine=engine, key=key, cache=cache) -> WindowSet:
                if part not in cache:
                    st = self.streams(fam, key, part)
                    n_pairs = int(math.ceil(2 * self.W * n * 1.15)) + 4 * self.W
                    cache[part] = engine.generate(build_schedule(n_pairs, (alice,), self.bob_bases, st), st, series_id=f"{fam}/{key}/{part}")
                    self._save_batch(cache[part], fam, key, part)
                ws = WindowSet.from_observation(conditional_observation(cache[part], alice_outcome=cls), self.encoder)
                if len(ws) < n:
                    raise RuntimeError(f"only {len(ws)} conditional windows for class {cls}, {n} needed")
                return ws.take(np.arange(n))

            split = self.pooled_split(make, fam, key)
            meta = {"conditional": True, "alice": alice.name, "noise": cond["noise"], "p": float(p),
                    "theory_auc_optimal": float(auc_from_dprime(conditional_dprime(p, self.W, len(self.bob_bases)))),
                    "classes": ["alice_outcome=0", "alice_outcome=1"]}
            self.run_contrast(fam, key, split, decoders, meta)

        unc = section["unconditional"]
        conds = tuple(alice_condition(c, self.theta) for c in unc["contrast"])
        for kind in unc["noise_types"]:
            noise = bob_noise(kind, float(unc["level"]))
            key = f"unconditional_{kind}_{unc['level']:g}"
            split = self.block_split(self.engine(noise), conds, fam, key)
            meta = {"conditional": False, "noise": kind, "level": float(unc["level"]), "bob_noise": to_jsonable(noise.bob),
                    "conditions": [c.name for c in conds]}
            self.run_contrast(fam, key, split, decoders, meta)

    def _source(self, name: str):
        if name == "quantum":
            return self.engine()
        if name == "lhv_bloch_vector":
            return BlochVectorLHV(self.p["data"]["bell_state"])
        raise ValueError(f"unknown source {name!r}")

    def run_e4(self, section: dict) -> None:
        fam = "E4_classical"
        decoders = self.decoders(section)
        lhv = section["unconditional_lhv"]
        conds = tuple(alice_condition(c, self.theta) for c in lhv["contrast"])
        split = self.block_split(self._source(lhv["source"]), conds, fam, "unconditional_lhv")
        self.run_contrast(fam, "unconditional_lhv", split, decoders,
                          {"source": lhv["source"], "conditions": [c.name for c in conds], "conditional": False})

        (a0, a1), (b0, b1) = theory.chsh_settings()
        for key in ("source_bob_only", "source_conditional"):
            spec = section[key]
            classes = spec["classes"]
            conditional = key == "source_conditional"
            setting = [a0.name, a1.name].index(spec["alice_setting"]) if conditional else None
            cache: dict[tuple[str, int], PairBatch] = {}

            def make(part: str, cls: int, n: int, key=key, classes=classes, conditional=conditional, setting=setting,
                     spec=spec, cache=cache) -> WindowSet:
                st = self.streams(fam, key, f"{part}_{classes[cls]}")
                factor = 4.6 if conditional else 1.0
                n_pairs = int(math.ceil(self.W * n * factor)) + (4 * self.W if conditional else 0)
                batch = self._source(classes[cls]).generate(build_schedule(n_pairs, (a0, a1), (b0, b1), st), st,
                                                            series_id=f"{fam}/{key}/{part}_{classes[cls]}")
                self._save_batch(batch, fam, key, f"{part}_{classes[cls]}")
                obs = conditional_observation(batch, labels=setting, alice_outcome=int(spec["alice_outcome"])) if conditional else batch.bob
                ws = WindowSet.from_observation(obs, self.encoder)
                if len(ws) < n:
                    raise RuntimeError(f"only {len(ws)} windows for {classes[cls]}, {n} needed")
                return ws.take(np.arange(n))

            split = self.pooled_split(make, fam, key)
            meta = {"classes": classes, "settings": "chsh", "conditional": conditional}
            if conditional:
                meta.update({"alice_setting": spec["alice_setting"], "alice_outcome": int(spec["alice_outcome"])})
            self.run_contrast(fam, key, split, decoders, meta)

    # ------------------------------------------------------------------ summaries
    def family_results(self, family: str) -> list[ContrastResult]:
        return [r for r in self.results if r.family == family]

    def null_tests(self, family: str) -> list[ContrastResult]:
        """Contrasts whose preregistered null hypothesis is AUC = 0.5 (Holm family). Positive
        controls (E2) and conditional data (they use Alice's outcomes) are not part of it."""
        if family == "E2_positive_controls":
            return []
        return [r for r in self.family_results(family) if not r.meta.get("conditional", False)]

    def holm(self, family: str, decoder: str | None = None) -> list[dict]:
        rows = self.null_tests(family)
        if decoder is not None:
            entries = [(r.key, r.evaluations[decoder].p_perm) for r in rows if decoder in r.evaluations]
        else:
            entries = [(f"{r.key}:{name}", ev.p_perm) for r in rows for name, ev in r.evaluations.items()]
        return holm_table(entries, self.alpha)

    def sensitivity(self) -> dict:
        rows = self.family_results("E2_positive_controls")
        if not rows:
            return {}
        n_grid = np.asarray(self.stats["sensitivity_n_grid"], dtype=float)
        power = float(self.stats["power"])
        out = {"n_per_class_grid": n_grid, "window_size": self.W, "alpha": self.alpha, "power": power, "leaks": {}}
        optimal_k = {"marginal": 4.0 * math.sqrt(self.W), "correlation": 2.0 * math.sqrt(self.W - 1)}
        for kind in ("marginal", "correlation"):
            pts = [r for r in rows if r.meta["leak"] == kind]
            if not pts:
                continue
            effects = [r.meta["effect"] for r in pts]
            entry = {"effects": effects, "optimal": {"k": optimal_k[kind],
                                                     "min_effect": min_detectable_effect(optimal_k[kind], n_grid, self.alpha, power)},
                     "decoders": {}}
            for name in pts[0].evaluations:
                fit = fit_slope(effects, [r.evaluations[name].auc for r in pts], [r.evaluations[name].auc_se for r in pts])
                entry["decoders"][name] = {**fit, "aucs": [r.evaluations[name].auc for r in pts],
                                           "min_effect": min_detectable_effect(fit["k"], n_grid, self.alpha, power),
                                           "efficiency_vs_optimal": (fit["k"] / optimal_k[kind]) ** 2 if fit["k"] else None}
            out["leaks"][kind] = entry
        return out

    def validity(self) -> dict:
        v = self.p["validity_checks"]
        checks = {}
        if "E0_stored" in self.families:
            rows = self.holm("E0_stored", self.primary)
            checks["V1"] = {"passed": not any(r["rejected"] for r in rows), "detail": rows}
        if "E2_positive_controls" in self.families:
            fam = {r.key: r for r in self.family_results("E2_positive_controls")}
            m = fam[f"marginal_{v['V2']['marginal_leak_eps']:g}"].evaluations[self.primary]
            checks["V2"] = {"passed": m.p_perm < self.alpha, "auc": m.auc, "p_perm": m.p_perm}
            c = fam[f"correlation_{v['V3']['correlation_leak_q']:g}"].evaluations[v["V3"]["decoder"]]
            checks["V3"] = {"passed": c.p_perm < self.alpha, "auc": c.auc, "p_perm": c.p_perm}
        if "E3_noise" in self.families:
            fam = {r.key: r for r in self.family_results("E3_noise")}
            cond = self.p["families"]["E3_noise"]["conditional"]
            ev = fam[f"conditional_{cond['noise']}_{v['V4']['p']:g}"].evaluations[self.primary]
            checks["V4"] = {"passed": ev.auc >= float(v["V4"]["min_auc"]), "auc": ev.auc}
        if "E1_unconditional" in self.families:
            ctl = [r.extra["train_permutation_control"] for r in self.family_results("E1_unconditional")
                   if "train_permutation_control" in r.extra]
            if ctl:
                c = ctl[0]
                se = c["sd"] / math.sqrt(c["n_permutations"]) if c["n_permutations"] > 1 else float("inf")
                checks["V5"] = {"passed": abs(c["mean"] - 0.5) <= float(v["V5"]["max_sigma"]) * se,
                                "mean_auc": c["mean"], "se": se}
        return checks

    def decision(self, validity: dict, replication: dict) -> dict:
        required = {"V1", "V2", "V3", "V4", "V5"}
        if set(self.families) != set(self.p["families"]) or not required <= set(validity):
            return {"outcome": "partial_run", "reason": "not all preregistered families were run"}
        valid = all(c["passed"] for c in validity.values())
        rows = self.holm("E1_unconditional", self.primary)
        rejected = [r["test"] for r in rows if r["rejected"]]
        e1 = self.family_results("E1_unconditional")
        equivalent = all(r.evaluations[self.primary].equivalent_to_chance for r in e1)
        if not valid:
            outcome = "inconclusive"
        elif not rejected:
            outcome = "no_signal" if equivalent else "inconclusive"
        else:
            confirmed = []
            for key in rejected:
                rep = replication.get(key)
                orig = next(r for r in e1 if r.key == key).evaluations[self.primary]
                if rep is not None:
                    ev = rep.evaluations[self.primary]
                    confirmed.append(ev.p_perm < self.alpha and np.sign(ev.auc - 0.5) == np.sign(orig.auc - 0.5))
            outcome = "signal_detected" if confirmed and all(confirmed) else "unreplicated_signal"
        return {"outcome": outcome, "validity_passed": valid, "e1_rejected": rejected, "e1_all_equivalent": equivalent,
                "rule": self.p["decision_rules"].get(outcome, "")}

    # ------------------------------------------------------------------ run
    def run(self) -> dict:
        t0 = time.perf_counter()
        runners = {"E0_stored": self.run_e0, "E1_unconditional": self.run_e1, "E2_positive_controls": self.run_e2,
                   "E3_noise": self.run_e3, "E4_classical": self.run_e4}
        self.log(f"{self.run_id}: preregistration {self.prereg.sha256[:12]} ({self.prereg.status})")
        for fam in self.p["families"]:
            if fam in self.families:
                self.log(f"[{fam}]")
                runners[fam](self.p["families"][fam])
        replication = {}
        if "E1_unconditional" in self.families:
            rejected = [r["test"] for r in self.holm("E1_unconditional", self.primary) if r["rejected"]]
            if rejected:
                self.log(f"[E1 replication] {rejected}")
                replication = self.replicate_e1(self.p["families"]["E1_unconditional"], rejected)
        validity = self.validity()
        report = {
            "experiment": NAME,
            "run_id": self.run_id,
            "preregistration": {"sha256": self.prereg.sha256, "status": self.prereg.status, "notes": list(self.prereg.notes),
                                "path": self.prereg.path, "content": self.p},
            "software": {"holo_quant": __version__, "numpy": np.__version__, "python": platform.python_version()},
            "encoder_hash": self.encoder.encoder_hash,
            "primary_decoder": self.primary,
            "families": {
                fam: {
                    "contrasts": [r.to_dict() for r in self.family_results(fam)],
                    "holm_primary": self.holm(fam, self.primary),
                    "holm_all_decoders": self.holm(fam),
                } for fam in list(self.families) + (["E1_replication"] if replication else [])
            },
            "sensitivity": self.sensitivity(),
            "validity": validity,
            "decision": self.decision(validity, replication),
            "runtime_s": time.perf_counter() - t0,
        }
        report = to_jsonable(report)   # the same plain form as decoding_report.json on disk
        if self.save:
            write_json(self.results_dir / "decoding_report.json", report)
            report["files"] = write_report(report, self.results_dir)
            self.log(f"report: {report['files']['markdown']}")
        return report
