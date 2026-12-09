"""One-way export of simulator output for external analysis (Vectron; stage S6).

A package is a set of named arrays in three groups plus a JSON manifest:

    bob/*          what Bob has: slot, basis, outcome (per series) -- the only group an analysis of
                   "what Bob can see" may read;
    alice_hidden/* Alice's actions and records, LABELLED hidden (for audits, never for Bob-side analysis);
    truth/*        evaluation labels (e.g. the symbol of each series);
    series/*       optional time series of the model (rho_B Bloch vector, correlation tensor, ...).

The manifest holds the model's description and premises, the scenario metadata, the SHA-256 of
every array, and the package format. The simulator never imports this module's consumers and
nothing here imports an analysis engine: analysis results cannot flow back into the physics
(checked by tests: physics modules import neither ``export`` nor ``holographic``).
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Mapping

import numpy as np

FORMAT = "holo_quant/qhkc_sim/export/v1"
GROUPS = ("bob", "alice_hidden", "truth", "series")


def _sha(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode() + b"|" + str(a.shape).encode() + b"|")
    h.update(a.tobytes())
    return h.hexdigest()


def make_package(arrays: Mapping[str, np.ndarray], meta: Mapping) -> dict:
    """``arrays``: {"group/name": array}; every group must be one of GROUPS."""
    out = {}
    for key, a in arrays.items():
        group = key.split("/", 1)[0]
        if group not in GROUPS or "/" not in key:
            raise ValueError(f"array name {key!r} must be '<group>/<name>' with group in {GROUPS}")
        arr = np.array(a, copy=True)
        if arr.dtype == object:
            raise ValueError(f"{key}: object arrays are not exportable")
        arr.setflags(write=False)
        out[key] = arr
    manifest = {"format": FORMAT, "meta": json.loads(json.dumps(dict(meta), default=str)),
                "arrays": {k: {"dtype": str(v.dtype), "shape": list(v.shape), "sha256": _sha(v)} for k, v in out.items()}}
    return {"arrays": out, "manifest": manifest}


def write_package(package: dict, path) -> Path:
    """Writes <path>.npz and <path>.json; refuses to overwrite."""
    base = Path(path)
    npz, js = base.with_suffix(".npz"), base.with_suffix(".json")
    if npz.exists() or js.exists():
        raise FileExistsError(f"{base} already exists")
    buf = io.BytesIO()
    np.savez_compressed(buf, **{k.replace("/", "__"): v for k, v in package["arrays"].items()})
    base.parent.mkdir(parents=True, exist_ok=True)
    npz.write_bytes(buf.getvalue())
    manifest = dict(package["manifest"], npz_sha256=hashlib.sha256(buf.getvalue()).hexdigest())
    js.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    return npz


def read_package(path, groups=GROUPS) -> dict:
    """Reads a package and verifies every array against the manifest; returns only ``groups``
    (read-only arrays)."""
    base = Path(path)
    npz, js = base.with_suffix(".npz"), base.with_suffix(".json")
    manifest = json.loads(js.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise ValueError("unknown package format")
    raw = npz.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["npz_sha256"]:
        raise ValueError("package file does not match its manifest")
    arrays = {}
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        for f in z.files:
            key = f.replace("__", "/", 1)
            if key.split("/", 1)[0] not in groups:
                continue
            a = z[f]
            if _sha(a) != manifest["arrays"][key]["sha256"]:
                raise ValueError(f"{key}: checksum mismatch")
            a.setflags(write=False)
            arrays[key] = a
    return {"arrays": arrays, "manifest": manifest}
