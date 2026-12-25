"""Own IBM experiment: plan, decision rules, circuits, protection of the free time. The parts with Qiskit run in .venv/ibm and are skipped elsewhere."""
import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from holo_quant.qhkc_ibm import __main__ as program
from holo_quant.qhkc_ibm import plan as planning, rhythm

LINE = [(k, k + 1) for k in range(29)]


def small(jobs=6, shots=2000, pairs=4, seed=5382):
    return planning.make("t", "fake_kingston", [[10 * g + k for k in range(5)] for g in range(pairs)], jobs, shots, 1e-4, seed)


def ideal(plan, s=2 ** -0.5):
    """P(A, B) of a Bell pair with E = +s, +s, +s, -s; without entanglement B is even."""
    out = np.zeros((len(plan["paths"]), 4, 4, 2, 2))
    for i in range(4):
        e = -s if i == 3 else s
        out[:, 0, i, 0] = out[:, 1, i, 0] = 0.5
        out[:, 2, i] = np.array([[1 + e, 1 - e], [1 - e, 1 + e]]) / 4
        out[:, 3, i, i % 2, i // 2] = 1
    return out


def verdict(test, seed, size=0.01, s=2 ** -0.5, **k):
    plan = small(**k)
    rng = np.random.default_rng(seed)
    return planning.analyse(plan, program.draw(plan, ideal(plan, s), len(plan["order"]), rng, test, size), list(range(len(plan["order"]))))


def test_paths_have_the_asked_length_and_do_not_touch():
    paths = planning.choose_paths(LINE, {k: 0.01 for k in range(30)}, 9)
    assert len(paths) == 5
    for p in paths:
        assert p[-1] - p[0] == 4
        assert all(abs(x - y) > 1 for q in paths if q is not p for x in p for y in q)


def test_plan_is_balanced_reproducible_and_sealed():
    a, b = small(), small()
    assert a == b and a["sha256"] == planning.digest(json.loads(json.dumps(a)))
    order = np.array(a["order"])
    for arm, n in planning.PER_JOB.items():
        for i in range(4):
            assert np.all(((order[..., 0] == planning.ARMS.index(arm)) & (order[..., 1] == i)).sum(-1) == n // 4)
    assert not np.array_equal(order[0, 0], order[0, 1]) and not np.array_equal(order[0, 0], order[1, 0])
    a["order"][0][0][0], a["order"][0][0][-1] = a["order"][0][0][-1], [9, 9]
    with pytest.raises(ValueError, match="changed"):
        planning.analyse(a, np.zeros((6, 160, 4, 2, 2)), list(range(6)))


def test_verdicts():
    assert verdict("channel", 1)["verdict"] == "unexplained"
    assert verdict("crosstalk", 2)["verdict"] == "crosstalk"
    assert verdict("none", 3, s=0.4)["verdict"] == "no entangled pair"
    r = verdict("channel", 4, size=0.01)
    assert r["entangled"] == [0, 1, 2, 3]
    for q in r["heard"]["silent"]["pairs"]:
        assert np.all(np.abs(np.abs(q["shift"]) - 0.01) < 4 * np.array(q["se"]))


def test_false_alarms_are_as_rare_as_promised_and_the_bound_holds():
    r = [verdict("none", 100 + k, jobs=3, shots=500, pairs=3) for k in range(200)]
    p = np.array([q["heard"]["silent"]["p"] for q in r])
    assert (p < 0.01).sum() <= 8 and 0.4 < p.mean() < 0.6
    assert sum(q["verdict"] == "nothing heard" for q in r) >= 185
    size = 0.004                                                                             # rms shift = size
    above = np.mean([verdict("channel", 400 + k, size, jobs=3, shots=500, pairs=3)["heard"]["silent"]["limit"] >= size for k in range(100)])
    assert above > 0.88


def rhythm_of(hertz, seed, arm_bits=None, **k):
    plan = small(jobs=3, shots=2000, pairs=4)
    rng, z = np.random.default_rng(seed), []
    for j in range(3):
        runs = program.draw_runs(plan, ideal(plan), j, rng, hertz, **k)
        if arm_bits is not None:
            runs = arm_bits(runs, rng)
        z.append(rhythm.amplitudes(runs >> 1, rhythm.NOMINAL_PERIOD))
    return rhythm.analyse(plan, np.array(z), [0, 1, 2], [0, 1, 2, 3], draws=300)


def test_rhythm_is_found_at_its_frequency_only():
    r = rhythm_of(20.93, 1, size=0.03)                                                       # inside the band of 20.8 Hz
    assert r["verdict"] == "schumann" and r["product schumann"]["p"] > 0.01 and r["silent comparison"]["p"] > 0.01
    top = np.max([r["silent schumann"]["score"][k] for k in rhythm.KINDS], axis=0)
    assert top.argmax() == 2 and abs(r["silent schumann"]["line_offset_hz"][2] - 0.13) < 0.03
    assert rhythm_of(24.0, 2, size=0.03)["verdict"] == "nothing"


def test_rhythm_of_the_chip_itself_gives_no_false_alarm():
    def hum(runs, rng):                                                                      # the same 7.83 Hz for all pairs, whatever is done to A
        t = (np.arange(runs.shape[-1]) * len(runs) + np.arange(len(runs))[:, None, None]) * rhythm.NOMINAL_PERIOD
        flip = rng.random(runs.shape) < 0.1 * (1 + np.cos(2 * np.pi * (7.83 * t + rng.random())))
        return np.where(flip, runs | 2, runs).astype(np.uint8)

    p = np.array([rhythm_of(0, 10 + k, hum)["silent schumann"]["p"] for k in range(12)])
    assert (p < 0.01).sum() <= 1 and p.mean() > 0.2


def test_order_of_runs_is_recognised():
    from holo_quant.qhkc_ibm.order import memory

    rng = np.random.default_rng(1)
    flip = rng.integers(0, 2, (30, 8))
    turns = {"one circuit after another": [(k, n) for k in range(30) for n in range(50)], "in turn, one run of each circuit": [(k, n) for n in range(50) for k in range(30)]}
    for name, sequence in turns.items():
        bits, last = np.zeros((30, 8, 50), int), np.zeros(8, int)
        for k, n in sequence:
            last = np.where(rng.random(8) < 0.3, 0, last) ^ flip[k]
            bits[k, :, n] = last
        m = memory(bits, flip)
        assert max(m, key=m.get) == name and m[name] > 0.5 and min(m.values()) < 0.1


def test_counts_follow_the_runs():
    runs = np.array([[[0, 1, 1, 2, 3, 3, 3]]], dtype=np.uint8)                                # A + 2 B
    assert program.count(runs)[0, 0].tolist() == [[1, 1], [2, 3]]


def test_nothing_is_sent_without_the_free_plan():
    def account(kind, usage):
        return SimpleNamespace(instances=lambda: [{"crn": "x", "plan": kind}], active_instance=lambda: "x", usage=lambda: usage)

    assert program.free_seconds(account("open", {"usage_remaining_seconds": 42})) == 42
    assert program.free_seconds(account("open", {"usage_remaining_ru": 3.5})) == 210
    assert program.free_seconds(account("open", {"usage_remaining_seconds": 500, "usage_remaining_ru": 0})) == 0
    for bad in (account("pay-as-you-go", {"usage_remaining_seconds": 42}), account("open", {})):
        with pytest.raises(SystemExit):
            program.free_seconds(bad)


@pytest.mark.parametrize("left, answer, sent", [(1000, "да", 2), (1000, "", 0), (50, "да", 0)])
def test_submit_asks_and_respects_the_time_left(tmp_path, monkeypatch, left, answer, sent):
    runtime = pytest.importorskip("qiskit_ibm_runtime")
    plan = small(pairs=1, shots=1500)
    plan["device"] = "ibm_test"
    plan["sha256"] = planning.digest(plan)
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "plan.json").write_text(json.dumps(plan))
    calls = []

    class Sampler:
        def __init__(self, mode):
            self.options = SimpleNamespace(execution=SimpleNamespace(), dynamical_decoupling=SimpleNamespace(), twirling=SimpleNamespace())

        def run(self, circuits, shots):
            calls.append((len(circuits), shots, self.options.max_execution_time))
            return SimpleNamespace(job_id=lambda: f"id{len(calls)}")

    account = SimpleNamespace(instances=lambda: [{"crn": "x", "plan": "open"}], active_instance=lambda: "x", usage=lambda: {"usage_remaining_seconds": left},
                              backend=lambda name: SimpleNamespace(num_qubits=5))
    monkeypatch.setattr(runtime, "SamplerV2", Sampler)
    monkeypatch.setattr(program, "service", lambda: account)
    monkeypatch.setattr(program, "ROOT", tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: answer)
    if sent:
        program.submit(SimpleNamespace(name="t", jobs=2))
        assert [r["id"] for r in json.loads((tmp_path / "t" / "jobs.json").read_text())] == ["id1", "id2"]
    else:
        with pytest.raises(SystemExit):
            program.submit(SimpleNamespace(name="t", jobs=2))
    assert len(calls) == sent


class Answer(list):
    metadata: dict


def test_fetch_and_analysis_with_a_failed_job(tmp_path, monkeypatch, capsys):
    plan = small(jobs=4, pairs=2)
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "t" / "jobs.json").write_text(json.dumps([{"job": j, "id": str(j)} for j in range(4)]))
    rng = np.random.default_rng(3)

    def answer(j):
        runs = program.draw_runs(plan, ideal(plan), j, rng)
        moment = datetime(2026, 1, 1)
        rows = Answer(SimpleNamespace(data=SimpleNamespace(**{f"c{g}": SimpleNamespace(array=q[g][:, None]) for g in range(2)})) for q in runs)
        rows.metadata = {"executor": SimpleNamespace(chunk_timing=[SimpleNamespace(start=moment, stop=moment + timedelta(seconds=36))])}
        return rows

    monkeypatch.setattr(program, "ROOT", tmp_path)
    states = ["DONE", "DONE", "ERROR", "RUNNING"]
    monkeypatch.setattr(program, "service", lambda: SimpleNamespace(job=lambda j: SimpleNamespace(status=lambda: states[int(j)], result=lambda: answer(int(j)), usage=lambda: 40,
                                                                                                              metrics=lambda: {"circuits_execution_time_ns": 160 * 2000 * 111700})))
    program.fetch(SimpleNamespace(name="t"))
    with pytest.raises(SystemExit):                                                          # one job is still running: no result yet
        program.analyse(SimpleNamespace(name="t", partial=False))
    program.analyse(SimpleNamespace(name="t", partial=True))
    assert "ГЛАВНОЕ" not in capsys.readouterr().out
    states[3] = "DONE"
    program.fetch(SimpleNamespace(name="t"))
    program.analyse(SimpleNamespace(name="t", partial=False))
    r = json.loads((tmp_path / "t" / "result.json").read_text())
    assert abs(json.loads((tmp_path / "t" / "jobs.json").read_text())[0]["period"] - 111.7e-6) < 1e-12
    assert r["jobs"] == 3 and r["verdict"] == "nothing heard" and r["rhythm"]["verdict"] == "nothing"
    assert "не учтены задания: [2]" in capsys.readouterr().out


def test_circuits_are_native_entangled_and_silent():
    pytest.importorskip("qiskit_aer")
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit

    from holo_quant.qhkc_ibm.circuits import build

    device = program.fake_device("fake_kingston")
    for steps in (2, 4, 6):
        plan = planning.make("t", "fake_kingston", planning.choose_paths(device.coupling_map.get_edges(), program.errors(device), 3, steps), 2, 100, 1e-4, 1)
        assert all(len(p) == steps + 1 for p in plan["paths"])
        assert not is_isa_circuit(build(plan, 0, 0, device.num_qubits), device.target)
        clean, noisy = program.probabilities(plan), program.probabilities(plan, device)
        for p in (clean, noisy):
            b = p.sum(-2)                                                                    # B alone: does it depend on a?
            assert np.allclose(b[:, :3, [0, 2]], b[:, :3, [1, 3]], atol=1e-9)
        e = clean[:, 2, :, 0, 0] + clean[:, 2, :, 1, 1] - clean[:, 2, :, 0, 1] - clean[:, 2, :, 1, 0]
        assert np.allclose(abs(e[:, 0] + e[:, 1] + e[:, 2] - e[:, 3]), 8 ** 0.5, atol=1e-6)
        assert np.allclose(clean[:, 3], ideal(plan)[:, 3], atol=1e-9)


def test_counts_are_read_from_a_real_sampler_result_in_the_right_order():
    pytest.importorskip("qiskit_aer")
    from qiskit_ibm_runtime import SamplerV2

    from holo_quant.qhkc_ibm.circuits import build

    device = program.fake_device("fake_kingston")
    plan = planning.make("t", "fake_kingston", planning.choose_paths(device.coupling_map.get_edges(), program.errors(device), 1), 2, 1000, 1e-4, 1)
    want = [next(k for k, c in enumerate(plan["order"][0][0]) if c == [arm, i]) for arm, i in ((3, 0), (3, 1), (3, 2), (3, 3), (0, 1), (2, 0))]
    counts = program.count(program.to_runs(SamplerV2(mode=device).run([build(plan, 0, k, device.num_qubits) for k in want], shots=1000).result(), 1))
    p = program.probabilities(plan, device)[0]
    for c, (arm, i) in zip(counts[:, 0], ((3, 0), (3, 1), (3, 2), (3, 3), (0, 1), (2, 0))):
        assert c.sum() == 1000 and np.all(np.abs(c / 1000 - p[arm, i]) < 0.08)
