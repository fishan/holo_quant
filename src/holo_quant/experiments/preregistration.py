"""Preregistration of the stage-4 decoding analysis.

``preregistration.yaml`` fixes hypotheses, data sizes, seeds, decoders, statistics and decision
rules BEFORE the confirmatory run. ``freeze`` stores its sha256 in ``preregistration.lock.json``;
``load`` compares the file with the lock and labels every run:

* ``confirmatory`` — the file is byte-identical to the frozen one;
* ``exploratory``  — no lock, a modified file (only with ``allow_exploratory``), or a scaled-down
                     development variant (``quick``).
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ..config import HOLO_BACKENDS, HOLO_RESPONSES, NOISE_TYPES, ENCODING_PRESETS

PREREG_FILE = "preregistration.yaml"
LOCK_FILE = "preregistration.lock.json"
FAMILIES = ("E0_stored", "E1_unconditional", "E2_positive_controls", "E3_noise", "E4_classical")
BASELINE_NAMES = ("counts_llr", "features_lda", "centroid")
REQUIRED = ("version", "seeds", "data", "encoder", "holographic", "decoders", "statistics", "families",
            "hypotheses", "validity_checks", "decision_rules")


class PreregistrationError(RuntimeError):
    pass


def file_sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def default_lock_path(path: Path | str) -> Path:
    return Path(path).with_name(LOCK_FILE)


def _check_decoder_lists(name: str, section: dict) -> None:
    for b in section.get("cube_backends", []):
        if b not in HOLO_BACKENDS:
            raise PreregistrationError(f"{name}: unknown backend {b!r}")
    for r in section.get("cube_responses", []):
        if r not in HOLO_RESPONSES:
            raise PreregistrationError(f"{name}: unknown response {r!r}")
    for p in section.get("ablation_presets", []):
        if p not in ENCODING_PRESETS:
            raise PreregistrationError(f"{name}: unknown encoder preset {p!r}")


def validate(data: dict) -> dict:
    missing = [k for k in REQUIRED if k not in data]
    if missing:
        raise PreregistrationError(f"preregistration lacks sections {missing}")
    unknown = set(data["families"]) - set(FAMILIES)
    if unknown:
        raise PreregistrationError(f"unknown families {sorted(unknown)}")
    primary = data["decoders"]["primary"]
    if primary["backend"] not in HOLO_BACKENDS or primary["response"] not in HOLO_RESPONSES:
        raise PreregistrationError(f"invalid primary decoder {primary}")
    bad = set(data["decoders"].get("baselines", [])) - set(BASELINE_NAMES)
    if bad:
        raise PreregistrationError(f"unknown baselines {sorted(bad)}")
    for name, section in data["families"].items():
        _check_decoder_lists(name, section)
        if primary["backend"] not in section.get("cube_backends", []) or primary["response"] not in section.get("cube_responses", []):
            raise PreregistrationError(f"{name}: the primary decoder must be among the family's decoders")
    v = data["validity_checks"]
    e2 = data["families"].get("E2_positive_controls")
    if e2:
        if v["V2"]["marginal_leak_eps"] not in e2["marginal_leak_eps"] or v["V3"]["correlation_leak_q"] not in e2["correlation_leak_q"]:
            raise PreregistrationError("V2 / V3 refer to effect sizes that E2 does not measure")
        if v["V3"]["decoder"] not in data["decoders"]["baselines"]:
            raise PreregistrationError("V3 refers to a baseline that is not registered")
    if e3 := data["families"].get("E3_noise"):
        if v["V4"]["p"] not in e3["conditional"]["p"]:
            raise PreregistrationError("V4 refers to a noise level that E3 does not measure")
    if e3:
        bad_noise = set(e3["unconditional"]["noise_types"]) - set(NOISE_TYPES)
        if bad_noise:
            raise PreregistrationError(f"unknown noise types {sorted(bad_noise)}")
    stats = data["statistics"]
    if not 0 < stats["alpha"] < 1 or not 0 < stats["equivalence_delta_auc"] < 0.5:
        raise PreregistrationError("invalid alpha or equivalence bound")
    d = data["data"]
    if d["n_train_per_class"] < 2 or d["n_test_per_class"] < 2:
        raise PreregistrationError("at least two windows per class are required")
    return data


@dataclass(frozen=True)
class Preregistration:
    data: dict
    sha256: str
    status: str                           # confirmatory | exploratory
    path: str | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    @classmethod
    def load(cls, path: Path | str = PREREG_FILE, lock_path: Path | str | None = None, *,
             allow_exploratory: bool = False) -> "Preregistration":
        path = Path(path)
        data = validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        digest = file_sha256(path)
        lock_path = Path(lock_path) if lock_path is not None else default_lock_path(path)
        if lock_path.exists():
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            if lock["sha256"] == digest:
                return cls(data, digest, "confirmatory", str(path), (f"frozen at {lock['frozen_at_utc']}",))
            note = f"file differs from the frozen version {lock['sha256'][:12]} ({lock['frozen_at_utc']})"
        else:
            note = "the preregistration has not been frozen"
        if not allow_exploratory:
            raise PreregistrationError(note + "; a confirmatory run is impossible (use the exploratory mode)")
        return cls(data, digest, "exploratory", str(path), (note,))

    @property
    def confirmatory(self) -> bool:
        return self.status == "confirmatory"

    def family(self, name: str) -> dict | None:
        return self.data["families"].get(name)

    def with_overrides(self, overrides: dict[str, Any], note: str) -> "Preregistration":
        """Exploratory variant: nested keys "a.b.c" replaced (development / quick runs)."""
        data = copy.deepcopy(self.data)
        for dotted, value in overrides.items():
            node = data
            keys = dotted.split(".")
            for key in keys[:-1]:
                node = node[key]
            node[keys[-1]] = value
        validate(data)
        digest = hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()
        return Preregistration(data, digest, "exploratory", self.path, self.notes + (note,))

    def quick(self, n_train: int = 24, n_test: int = 24, seed_offset: int = 7_000_000) -> "Preregistration":
        """Small development variant with DIFFERENT seeds (never touches the registered series)."""
        seeds = {k: int(v) + seed_offset for k, v in self.data["seeds"].items()}
        overrides = {
            "seeds": seeds,
            "data.n_train_per_class": n_train,
            "data.n_test_per_class": n_test,
            "statistics.n_permutations": 500,
            "statistics.n_train_permutations": 3,
        }
        return self.with_overrides(overrides, f"quick development variant: {n_train}/{n_test} windows per class, seeds +{seed_offset}")


def freeze(path: Path | str = PREREG_FILE, lock_path: Path | str | None = None, *, force: bool = False) -> dict:
    path = Path(path)
    validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    lock_path = Path(lock_path) if lock_path is not None else default_lock_path(path)
    if lock_path.exists() and not force:
        raise PreregistrationError(f"{lock_path} exists: the preregistration is already frozen")
    lock = {
        "file": path.name,
        "sha256": file_sha256(path),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    lock_path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return lock
