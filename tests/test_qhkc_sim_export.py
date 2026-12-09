"""QHKC-sim v2, stage S6: one-way export packages and the Vectron analysis of Bob's records."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from holo_quant.qhkc_sim.bridge import SlotLaw, auc_summary, key_protocol, keyed_series
from holo_quant.qhkc_sim.export import make_package, read_package, write_package
from holo_quant.qhkc_sim.sampling import stream
from holo_quant.qhkc_sim.studies import s6_vectron as s6

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "holo_quant" / "qhkc_sim"


def _package():
    return make_package({"bob/outcome": np.array([[1, -1, 1]], dtype=np.int8), "alice_hidden/action": np.array([[1, 0, 1]]),
                         "truth/symbol": np.array([1], dtype=np.uint8), "series/t": np.linspace(0, 1, 3)},
                        {"kind": "test", "note": "x"})


def test_package_roundtrip_groups_and_guards(tmp_path):
    pkg = _package()
    path = write_package(pkg, tmp_path / "p")
    full = read_package(path)
    assert set(full["arrays"]) == set(pkg["arrays"])
    for k, a in pkg["arrays"].items():
        assert np.array_equal(full["arrays"][k], a) and full["arrays"][k].dtype == a.dtype
        assert not full["arrays"][k].flags.writeable
    assert set(read_package(path, groups=("bob",))["arrays"]) == {"bob/outcome"}
    with pytest.raises(FileExistsError):
        write_package(pkg, tmp_path / "p")
    with pytest.raises(ValueError):
        make_package({"secret/x": np.zeros(2)}, {})
    with pytest.raises(ValueError):
        make_package({"bob/x": np.array([object()])}, {})


def test_tampered_package_is_rejected(tmp_path):
    path = write_package(_package(), tmp_path / "p")
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    path.write_bytes(bytes(raw))
    with pytest.raises(Exception):
        read_package(path)
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert manifest["format"].startswith("holo_quant/qhkc_sim/export")


def test_physics_never_imports_the_export_or_an_analysis_engine():
    """One-way dependency: only studies/ may import holographic (Vectron) or the export module."""
    for f in PKG.rglob("*.py"):
        rel = f.relative_to(PKG).as_posix()
        if rel.startswith("studies/") or rel in ("export.py", "bridge.py"):
            continue
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("holographic") and not (node.level == 1 and mod.split(".")[0] == "export"), f
            if isinstance(node, ast.Import):
                assert not any("holographic" in a.name for a in node.names), f
    export_src = ast.parse((PKG / "export.py").read_text(encoding="utf-8"))
    mods = {n.module for n in ast.walk(export_src) if isinstance(n, ast.ImportFrom)}
    assert not any(m and ("holographic" in m or "qhkc" in m) for m in mods)


def test_vectron_key_decoder_planted_and_null():
    proto = key_protocol(5199, 16, 64)
    dec = s6.VectronKeyDecoder(proto.keys, 3, 2048, 5199)
    same = [SlotLaw([((), 0), ((), 1)], np.array([0.5, 0.5]))] * 3
    biased = [SlotLaw([((), 0), ((), 1)], np.array([0.85, 0.15]))] * 3
    for name, laws, check in (("planted", {"plus": biased, "minus": same}, lambda a: a > 0.95),
                              ("null", {"plus": same, "minus": same}, lambda a: 0.3 < a < 0.7)):
        rb, rs = stream(5199, "b", name), stream(5199, "s", name)
        y = np.repeat([0, 1], 50)
        views = [keyed_series(laws, proto.keys, int(s), 64, rb, rs)[0] for s in y]
        basis = np.array([v.basis for v in views])
        slot = np.array([v.slot for v in views])
        out = np.array([v.outcome for v in views])
        vs = dec.scores(basis, slot, out)
        mf = s6.matched_filter(proto.keys, slot, out)
        assert check(auc_summary(vs, y)["auc"]), name
        assert np.corrcoef(vs, mf)[0, 1] > 0.9


def test_s6_config_guard(tmp_path):
    cfg = s6.load_config(ROOT / "configs" / "qhkc_sim_s6.json")
    assert [p["id"] for p in cfg["predictions"]] == ["V1", "V2", "V3", "V4"]
    (tmp_path / "packages").mkdir()
    assert s6.main(["--config", str(ROOT / "configs" / "qhkc_sim_s6.json"), "--out", str(tmp_path)]) == 2
