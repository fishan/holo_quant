"""Stage E of the v3 validation: isolation of physics and analysis, exact ceilings, statistics."""
import ast
import json
from pathlib import Path

import numpy as np
import pytest

from holo_quant.qhkc_sim.export import read_package
from holo_quant.qhkc_v3 import stage_e, stage_e_data

ROOT = Path(__file__).resolve().parents[1]


def config():
    c = json.loads((ROOT / "configs" / "qhkc_sim_v3_stage_e.json").read_text(encoding="utf-8"))
    c["physics"].update(n_train=[100, 400], n_test=1200)
    return c


def imports(path) -> set:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            out |= {f"{node.module or ''}.{a.name}" for a in node.names}
    return out


def test_physics_never_imports_the_analysis_and_the_analysis_no_physics():
    src = ROOT / "src" / "holo_quant"
    physics = [*(src / "qhkc_sim").glob("*.py"), *(src / "qhkc_sim" / "models").glob("*.py"), *(src / "qhkc_ref").glob("*.py"), src / "qhkc_v3" / "stage_e_data.py"]
    for f in physics:
        assert not any(w in i for i in imports(f) for w in ("axis_manifold", "torch", "stage_e_analysis")), f
    used = {i for i in imports(src / "qhkc_v3" / "stage_e_analysis.py") if "qhkc" in i}
    assert used == {"qhkc_sim.export.read_package"}


def test_export_separates_labels_and_the_analysis_refuses_test_labels(tmp_path):
    from holo_quant.qhkc_v3 import stage_e_analysis as a

    stage_e_data.export(config()["physics"], 5391, tmp_path)
    for t in ("null", "pairs"):
        pub = read_package(tmp_path / "public" / t)
        assert set(pub["arrays"]) == {"series/train", "series/val", "series/test"} and "category" not in json.dumps(pub["manifest"])
        assert set(read_package(tmp_path / "labels" / t)["arrays"]) == {"truth/train", "truth/val"}
        with pytest.raises(ValueError):
            a.load(tmp_path / "public" / t, tmp_path / "test" / t)
    x, y = a.load(tmp_path / "public" / "pairs", tmp_path / "labels" / "pairs")
    assert x["test"].shape == (1200, 48) and len(y["train"]) == 400
    c = dict(config()["analysis"], epochs=2, initialisations=1, networks={k: v[:1] for k, v in config()["analysis"]["networks"].items()})
    for m in ("matched_filter", "holo_memory", "logistic", "axis_network"):
        assert np.isfinite(a.analyse(tmp_path / "public" / "pairs", tmp_path / "labels" / "pairs", m, 100, 1, c)[0]).all()


def test_likelihood_ratios_are_exact():
    """Brute force over all records of short versions of the tasks."""
    import itertools

    c = config()["physics"]
    c["memory"]["steps"] = 6
    c["pairs"]["groups"] = 3
    c["triples"]["groups"] = 2
    t = stage_e_data.tasks(c)
    for name in ("memory", "pairs", "triples"):
        sample, llr = t[name][:2]
        x = np.array(list(itertools.product((1, -1), repeat=6)), dtype=np.int8)
        l = llr(x)
        code = lambda z: ((1 - z) // 2 @ (1 << np.arange(6))).astype(int)              # noqa: E731
        n = 60000
        y = np.arange(2 * n) % 2
        z = code(sample(y, np.random.default_rng(5392)))
        f1, f0 = np.bincount(z[y == 1], minlength=64)[code(x)] / n, np.bincount(z[y == 0], minlength=64)[code(x)] / n
        p0 = (f1 + f0) / (1 + np.exp(l))                                                # expected share of class 0 in every cell
        assert np.sum((f0 - p0) ** 2 / np.maximum(p0 * np.exp(l) / (1 + np.exp(l)) / n, 1e-12)) < 64 + 5 * np.sqrt(128)


def test_delong_and_holm():
    rng = np.random.default_rng(5393)
    y = np.arange(4000) % 2
    a, b = y + rng.normal(size=4000) * 1.5, y + rng.normal(size=4000) * 3
    d, se, p = stage_e.compare(a, b, y)
    assert abs(d - (stage_e_data.auc(a[y == 1], a[y == 0]) - stage_e_data.auc(b[y == 1], b[y == 0]))) < 1e-12 and p < 1e-6 and 0.005 < se < 0.02
    assert stage_e.against_chance(rng.normal(size=4000), y)[2] > 1e-3
    assert stage_e.holm({"a": 0.01, "b": 0.02, "c": 0.5}) == {"a": 0.03, "b": 0.04, "c": 0.5}
