"""Leakage audit of QHKC: Bob's decoders must see nothing but his own record and the agreed keys.

Checks (each returns a list of problems; empty = passed):

* ``audit_view``        - type and exact field set of a BobView, dtypes, clock = 0..N-1, outcomes +-1;
* ``audit_arrays``      - serialised Bob data contain only the allowed names (no symbol / chip / seed ...);
* ``audit_imports``     - decoders.py / view.py / key_holocube.py import nothing from the simulator, Alice
                          or controls;
* ``audit_builtins``    - the same modules call no builtin that reaches files, code or namespaces
                          (open, eval, exec, compile, __import__, globals, locals, vars, breakpoint, input);
* ``audit_signatures``  - every public decoder function (decoders.py, key_holocube.py) takes only view /
                          views / protocol / features / declared configuration, never labels;
* ``audit_key_decoder`` - the key-driven HoloCube decoder: memory = the two key holograms only (one item
                          per cube, unchanged by decoding), no fit / label input, output independent of the
                          synthetic flag, of the hidden record, of batch composition and of trial order;
* ``audit_invariance``  - decoder output unchanged when the hidden record is replaced (no back door);
* ``audit_clock``       - slots identical for every scenario; Bob's basis schedule identical for C0/C1/C2
                          with the same streams (it is drawn from Bob's own stream only);
* ``audit_common_randomness`` - with order 'bob_first' in the pair stream, Bob's outcomes are BITWISE
                          identical under C0, C1 and C2 for the same streams (his outcome is drawn from the
                          joint table's Bob marginal before Alice's outcome; equality is not imposed, it is
                          what the joint table gives).
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
from pathlib import Path

import numpy as np

from . import decoders, key_holocube
from .key_holocube import KeyHoloCubeConfig, KeyHoloCubeDecoder
from .model import PhysicsConfig, SeriesRecord, program_constant, program_idle, simulate
from .view import BobView, Protocol

ALLOWED_ARRAYS = set(BobView.FIELDS)
FORBIDDEN_TOKENS = ("symbol", "alice", "chip", "program", "label", "seed", "hidden", "instrument", "scenario", "key")
ALLOWED_DECODER_IMPORTS = {"__future__", "hashlib", "typing", "numpy", "config", "holographic.pair", "view"}
DECODER_MODULES = ("decoders.py", "view.py", "key_holocube.py")
FORBIDDEN_BUILTINS = {"open", "eval", "exec", "compile", "__import__", "globals", "locals", "vars", "breakpoint",
                      "input"}
ALLOWED_PARAMETERS = {"view", "views", "protocol", "symbol", "eps", "threshold", "x", "y", "profiles", "z",
                      "symbols", "self", "ridge", "max_iter", "dimension", "codebook_seed", "scale",
                      # key_holocube: declared configuration and Bob-local intermediate quantities only
                      "config", "codebook", "n_bases", "frame_length", "counts", "holograms", "n_events",
                      "response", "codebook_kind", "tie_tolerance", "beta", "p", "args"}
LABEL_PARAMETERS = {"y", "label", "labels", "symbol", "symbols", "target", "truth"}


def audit_view(view) -> list[str]:
    problems = []
    if type(view) is not BobView:
        return [f"not a BobView: {type(view).__name__}"]
    fields = {f.name for f in dataclasses.fields(view)}
    if fields != set(BobView.FIELDS):
        problems.append(f"unexpected fields {sorted(fields)}")
    if not np.array_equal(view.slot, np.arange(len(view))):
        problems.append("slot is not the agreed clock 0..N-1")
    for name, dt in (("slot", np.int64), ("basis", np.uint8), ("outcome", np.int8)):
        arr = getattr(view, name)
        if arr.dtype != dt or arr.flags.writeable:
            problems.append(f"{name}: dtype {arr.dtype} / writeable {arr.flags.writeable}")
    return problems


def audit_arrays(arrays: dict) -> list[str]:
    problems = [f"unexpected array {k!r}" for k in arrays if k not in ALLOWED_ARRAYS]
    problems += [f"forbidden token in {k!r}" for k in arrays if any(t in k.lower() for t in FORBIDDEN_TOKENS)]
    problems += [f"object array {k!r}" for k, v in arrays.items() if np.asarray(v).dtype == object]
    return problems


def audit_imports(sources: dict[str, str] | None = None) -> list[str]:
    """``sources``: {module file name: source text} to audit instead of the installed decoders / view."""
    problems = []
    sources = _sources(sources)
    for mod, text in sources.items():
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                name = node.module or ""
                ok = name in ALLOWED_DECODER_IMPORTS or (mod == "view.py" and name in ("keys", "dataclasses"))
                if not ok:
                    problems.append(f"{mod}: from {'.' * node.level}{node.module} import ...")
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] not in ALLOWED_DECODER_IMPORTS:
                        problems.append(f"{mod}: import {a.name}")
    return problems


def _sources(sources: dict[str, str] | None) -> dict[str, str]:
    return sources or {m: Path(__file__).with_name(m).read_text(encoding="utf-8") for m in DECODER_MODULES}


def audit_builtins(sources: dict[str, str] | None = None) -> list[str]:
    """No call of (or reference to) a builtin that opens files, evaluates code or exposes namespaces."""
    problems = []
    for mod, text in _sources(sources).items():
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Name) and node.id in FORBIDDEN_BUILTINS:
                problems.append(f"{mod}: line {node.lineno}: {node.id}")
    return problems


def _public_functions(module):
    for name, obj in vars(module).items():
        if name.startswith("_") or getattr(obj, "__module__", None) != module.__name__:
            continue
        funcs = [obj] if inspect.isfunction(obj) else [m for m in vars(obj).values() if inspect.isfunction(m)] \
            if inspect.isclass(obj) else []
        for f in funcs:
            yield name, f


def audit_signatures() -> list[str]:
    problems = []
    for module in (decoders, key_holocube):
        for name, f in _public_functions(module):
            bad = set(inspect.signature(f).parameters) - ALLOWED_PARAMETERS
            if bad:
                problems.append(f"{module.__name__}.{name}.{f.__name__}: parameters {sorted(bad)}")
    return problems


def audit_key_decoder(decoder: KeyHoloCubeDecoder, record: SeriesRecord, others: list[BobView]) -> list[str]:
    """Integrity of the key-driven HoloCube decoder on one record (+ a few other views)."""
    problems = []
    if hasattr(decoder, "fit") or hasattr(decoder, "train"):
        problems.append("key decoder exposes a training method")
    for name, f in _public_functions(key_holocube):
        if set(inspect.signature(f).parameters) & LABEL_PARAMETERS:
            problems.append(f"{name}.{f.__name__} accepts a label-like parameter")
    if decoder.pair.cube_0.n_items != 1 or decoder.pair.cube_1.n_items != 1:
        problems.append("a cube holds something other than exactly one key hologram")
    for k in (0, 1):
        h = decoder.key_holograms[k]
        cos = abs(np.vdot(decoder.prototypes[k], h)) / np.linalg.norm(h)
        if cos < 1 - 1e-9:
            problems.append(f"cube {k} prototype is not the key hologram H_{k} (cos {cos:.6f})")
    before = decoder.fingerprint()
    view = record.bob
    flipped = BobView(view.slot, view.basis, view.outcome, view.basis_catalog, synthetic=not view.synthetic)
    clone = BobView(**{k: getattr(view, k) for k in BobView.FIELDS})
    ref = decoder.decode(view)
    for label, v in (("synthetic flag", flipped), ("hidden record removed", clone)):
        if decoder.decode(v)["delta"] != ref["delta"]:
            problems.append(f"decoder output changed ({label})")
    batch = [view, *others]
    fwd = decoder.decode_many(batch)["delta"]
    rev = decoder.decode_many(batch[::-1])["delta"][::-1]
    single = np.array([decoder.decode(v)["delta"] for v in batch])
    if not (np.allclose(fwd, rev, rtol=0, atol=1e-12) and np.allclose(fwd, single, rtol=0, atol=1e-12)):
        problems.append("decoder output depends on batch composition or order")
    if decoder.fingerprint() != before:
        problems.append("decoder memory changed while decoding (training on data)")
    return problems


def audit_invariance(record: SeriesRecord, protocol: Protocol) -> list[str]:
    """Decoder outputs depend on record.bob only: recompute after dropping the hidden record entirely."""
    before = decoders.series_features(record.bob, protocol)
    clone = BobView(**{k: getattr(record.bob, k) for k in ("slot", "basis", "outcome", "basis_catalog", "synthetic")})
    after = decoders.series_features(clone, protocol)
    return [] if before == after else ["decoder output changed when the hidden record was removed"]


def audit_clock(protocol: Protocol, cfg: PhysicsConfig, streams_factory) -> list[str]:
    recs = [simulate(protocol, prog, cfg, streams_factory(), "audit")
            for prog in (program_idle(protocol), program_constant(protocol, 0), program_constant(protocol, 1))]
    problems = []
    if not all(np.array_equal(r.bob.slot, recs[0].bob.slot) for r in recs):
        problems.append("slots differ between scenarios")
    if not all(np.array_equal(r.bob.basis, recs[0].bob.basis) for r in recs):
        problems.append("Bob's basis schedule depends on Alice's program")
    return problems


def audit_common_randomness(protocol: Protocol, cfg: PhysicsConfig, streams_factory) -> dict:
    cfg = PhysicsConfig(**{**cfg.__dict__, "order": "bob_first", "model": "pair_stream", "bob_eta": 1.0})
    recs = {name: simulate(protocol, prog, cfg, streams_factory(), "audit")
            for name, prog in (("C0", program_idle(protocol)), ("C1", program_constant(protocol, 0)),
                               ("C2", program_constant(protocol, 1)))}
    diff = {f"{a}-{b}": int(np.sum(recs[a].bob.outcome != recs[b].bob.outcome))
            for a, b in (("C0", "C1"), ("C0", "C2"), ("C1", "C2"))}
    return {"differing_outcomes": diff, "n": protocol.n_slots, "identical": all(v == 0 for v in diff.values())}


def run_audit(protocol: Protocol, cfg: PhysicsConfig, streams_factory) -> dict:
    rec = simulate(protocol, program_constant(protocol, 1), cfg, streams_factory(), "audit")
    checks = {"view": audit_view(rec.bob), "arrays": audit_arrays(rec.bob.to_arrays()), "imports": audit_imports(),
              "builtins": audit_builtins(), "signatures": audit_signatures(), "invariance": audit_invariance(rec, protocol),
              "clock": audit_clock(protocol, cfg, streams_factory)}
    others = [simulate(protocol, prog, cfg, streams_factory(), "audit").bob
              for prog in (program_idle(protocol), program_constant(protocol, 0))]
    checks["key_decoder"] = audit_key_decoder(KeyHoloCubeDecoder(protocol, KeyHoloCubeConfig(dimension=1024)), rec, others)
    common = audit_common_randomness(protocol, cfg, streams_factory)
    return {"checks": checks, "common_randomness": common,
            "passed": all(not v for v in checks.values()) and common["identical"]}
