"""One-way export of simulator output for external analysis (Vectron; stage S6).

A package is a set of named arrays in three groups plus a JSON manifest:

    bob/*          what Bob has: slot, basis, outcome (per series) -- the only group an analysis of
                   "what Bob can see" may read;
    alice_hidden/* Alice's actions and records, LABELLED hidden (for audits, never for Bob-side analysis);
    truth/*        evaluation labels (e.g. the symbol of each series);
    series/*       optional time series of the model (rho_B Bloch vector, correlation tensor, ...).

The manifest holds the model's description and premises, the scenario metadata, the SHA-256 of
every array, and the package format.

Format v2 (audit 2026-12): the metadata are split into ``meta`` (public: what Bob may know -- the
agreed keys, basis catalogue, timing, model description) and ``hidden_meta`` (seeds, the
condition with Alice's action names and control flags, ...). A read that does not request
``alice_hidden`` or ``truth`` gets the manifest WITHOUT ``hidden_meta``. In format v1 (S6 run at
057abe6) everything was in ``meta`` and was returned to Bob-side reads -- including the seed, from
which the series order (truth) and the source uniforms can be regenerated (docs/qhkc_sim/AUDIT.md).
v1 packages remain readable; their Bob-side manifests are marked ``legacy_meta_not_separated``.

Format v2 keeps the hidden metadata and the hidden arrays IN THE SAME FILES as Bob's arrays: they are
withheld only by ``read_package``; anyone with file access sees them (audit part B). Format v3
(``write_split_package``) writes two separate packages: the PUBLIC one (``bob`` / ``series`` arrays,
public metadata, checksums of these arrays only) and the HIDDEN one (``alice_hidden`` / ``truth``
arrays, ``hidden_meta``) into a different directory. A Bob-side analysis is given the public
directory only. The simulator never imports this module's consumers and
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
FORMAT_V2 = "holo_quant/qhkc_sim/export/v2"
FORMAT_V3 = "holo_quant/qhkc_sim/export/v3"
FORMAT_V3_HIDDEN = "holo_quant/qhkc_sim/export/v3-hidden"
PUBLIC_GROUPS = ("bob", "series")
GROUPS = ("bob", "alice_hidden", "truth", "series")
HIDDEN_READERS = ("alice_hidden", "truth")      # groups whose readers may see hidden_meta


def _sha(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode() + b"|" + str(a.shape).encode() + b"|")
    h.update(a.tobytes())
    return h.hexdigest()


def make_package(arrays: Mapping[str, np.ndarray], meta: Mapping, hidden_meta: Mapping | None = None) -> dict:
    """``arrays``: {"group/name": array}; every group must be one of GROUPS. With ``hidden_meta``
    the package is format v2 (public / hidden metadata separated); without it, format v1."""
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
    manifest = {"format": FORMAT if hidden_meta is None else FORMAT_V2,
                "meta": json.loads(json.dumps(dict(meta), default=str)),
                "arrays": {k: {"dtype": str(v.dtype), "shape": list(v.shape), "sha256": _sha(v)} for k, v in out.items()}}
    if hidden_meta is not None:
        manifest["hidden_meta"] = json.loads(json.dumps(dict(hidden_meta), default=str))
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
    if manifest.get("format") not in (FORMAT, FORMAT_V2, FORMAT_V3, FORMAT_V3_HIDDEN):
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
    if not set(groups) & set(HIDDEN_READERS):
        if manifest["format"] == FORMAT_V2:
            manifest = {k: v for k, v in manifest.items() if k != "hidden_meta"}
            manifest["arrays"] = {k: v for k, v in manifest["arrays"].items() if k.split("/", 1)[0] in groups}
        elif manifest["format"] == FORMAT:
            manifest = dict(manifest, legacy_meta_not_separated=True)
    return {"arrays": arrays, "manifest": manifest}


def _write(arrays: dict, manifest: dict, base: Path) -> Path:
    npz, js = base.with_suffix(".npz"), base.with_suffix(".json")
    if npz.exists() or js.exists():
        raise FileExistsError(f"{base} already exists")
    buf = io.BytesIO()
    np.savez_compressed(buf, **{k.replace("/", "__"): v for k, v in arrays.items()})
    base.parent.mkdir(parents=True, exist_ok=True)
    npz.write_bytes(buf.getvalue())
    js.write_text(json.dumps(dict(manifest, npz_sha256=hashlib.sha256(buf.getvalue()).hexdigest()), indent=1,
                             ensure_ascii=False), encoding="utf-8", newline="\n")
    return npz


def write_split_package(package: dict, public_path, hidden_path) -> tuple[Path, Path]:
    """Format v3: public file (bob / series arrays, public meta) and hidden file (alice_hidden / truth
    arrays, hidden_meta) in different places. Refuses to overwrite."""
    m = package["manifest"]
    pub = {k: v for k, v in package["arrays"].items() if k.split("/", 1)[0] in PUBLIC_GROUPS}
    hid = {k: v for k, v in package["arrays"].items() if k.split("/", 1)[0] not in PUBLIC_GROUPS}
    p = _write(pub, {"format": FORMAT_V3, "meta": m["meta"], "arrays": {k: m["arrays"][k] for k in pub}}, Path(public_path))
    h = _write(hid, {"format": FORMAT_V3_HIDDEN, "hidden_meta": m.get("hidden_meta", {}),
                     "arrays": {k: m["arrays"][k] for k in hid},
                     "public_npz_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}, Path(hidden_path))
    return p, h
