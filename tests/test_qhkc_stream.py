"""The simulated ether and the tuner: isolation, laws, locking on, silence without a stream."""
import ast
import json
from pathlib import Path

import numpy as np

from holo_quant.qhkc_stream import ether, study, tuner

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs" / "qhkc_stream.json").read_text(encoding="utf-8"))
C = {**CFG["ether"], **CFG["tuner"]}


def names(module) -> set:
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    return {f"{n.module or ''}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}


def tune(kind, level, number=0):
    x, s, truth = ether.session([5392, number], kind, level, C)
    n = len(s) // 2
    out, found = tuner.read(tuner.flatten(x), s[:n], np.arange(n), np.arange(n, 2 * n), C["block"], C, (*tuner.SEARCHES, "auto"))
    return tuner.auc(out["auto"], s[n:]), found, truth


def test_ether_and_tuner_do_not_know_each_other():
    assert not any("tuner" in n or "axis_mix" in n for n in names(ether))
    assert not any("ether" in n or "qhkc_sim" in n or "qhkc_v3" in n for n in names(tuner))


def test_schedule_is_balanced_and_noise_has_unit_level():
    x, s, _ = ether.session(5392, "silence", 0.0, {**C, "foreign": 0})
    assert s[:128].sum() == s[128:].sum() == 0 and np.allclose(x.std(1), 1, atol=0.05)
    on = ether.switched(np.array([1, -1, 1]), 4, 2, 16)
    assert on.tolist() == [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0]


def test_link_keeps_the_power_of_every_channel():
    x, s, truth = ether.session(5393, "link", 1.0, {**C, "foreign": 0, "blocks": 1024})
    y, _ = tuner.part(x, np.arange(1024), C["block"], truth["delay"])
    p = (y ** 2).mean(2)
    assert np.all(np.abs(p[:, s > 0].mean(1) / p[:, s < 0].mean(1) - 1) < 0.06)
    corr = [abs(np.mean(y[0, s == v] * y[1, s == v])) for v in (1, -1)]
    assert corr[0] > 0.7 and corr[1] < 0.1


def test_tuner_recovers_the_true_period_and_reads_all_kinds():
    found = {k: tune(k, a, 3) for k, a in (("tone", 0.2), ("code", 0.2), ("drift", 0.2), ("link", 0.3))}
    assert all(v[0] > 0.9 for v in found.values()), {k: v[0] for k, v in found.items()}
    assert found["code"][1]["auto"] == "code" and found["link"][1]["auto"] == "bands"      # a strong tone is read well by either search
    period, u = found["code"][1]["code"][2], found["code"][2]["waveform"]
    assert np.allclose(u[:, period:], u[:, :-period])


def test_quantum_records():
    assert np.abs(np.diff(ether.laws(0.0), axis=0)).max() < 1e-12 < 1e-3 < np.abs(np.diff(ether.laws(0.06), axis=0)).max()
    assert tune("coupled", 0.0)[0] > 0.7 and abs(tune("entangled", 0.0)[0] - 0.5) < 0.2


def test_threshold_and_judge():
    assert study.threshold([1, 2, 4], [0.9, 1, 1]) == 1 and study.threshold([1, 2, 4], [0, 0.1, 0.2]) == np.inf
    assert abs(study.threshold([1, 4], [0.6, 1.0]) - 2) < 1e-12
    s = np.repeat([1, -1], 64)
    assert study.judge(s + np.arange(128) * 1e-6, s)[1] < 1e-10 and study.judge(np.tile([0.0, 1.0], 64), s)[0] == 0.5
