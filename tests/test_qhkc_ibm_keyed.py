"""Rhythm experiment: plan, decision rules, circuit, protection of the free time. The parts with Qiskit run in .venv/ibm and are skipped elsewhere."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from holo_quant.qhkc_ibm import __main__ as program, keyed, plan as planning, series


def small(pairs=6, jobs=2, rounds=60, seed=5384):
    return keyed.make("t", "fake_kingston", [[10 * g + k for k in range(5)] for g in range(pairs)], [100, 102, 104], jobs, rounds, seed)


def ideal(plan, s=2 ** -0.5):
    """[pair, entangled, a, b, A, B]"""
    out = np.full((len(plan["paths"]), 2, 2, 2, 2, 2), 0.25)
    for a in (0, 1):
        for b in (0, 1):
            e = s if a and b else -s                                                         # -cos(A + B)
            out[:, 1, a, b] = np.array([[1 + e, 1 - e], [1 - e, 1 + e]]) / 4
    return out


def run(test="none", size=0.0, seed=1, s=2 ** -0.5, turn=True, **k):
    plan, rng = small(**k), np.random.default_rng(seed)
    return keyed.analyse(plan, [keyed.draw(plan, ideal(plan, s), j, rng, test, size, turn) for j in range(plan["jobs"])], list(range(plan["jobs"])))


def test_plan_is_a_balanced_square_wave_with_random_beginnings():
    p = small()
    assert p["sha256"] == planning.digest(json.loads(json.dumps(p))) and p == small()
    for job in range(3):
        assert len(set(p["begin"][job])) > 3
        for c, start in zip(np.array(p["cells"][job]), p["begin"][job]):
            c = np.roll(c, -start, axis=0)
            assert np.all(c[:150, 1] == 1) and np.all(c[150:, 1] == 0)
            for half in (c[:150], c[150:]):
                assert [int(((half[:, 0] == e) & (half[:, 2] == b)).sum()) for e in (1, 0) for b in (0, 1)] == [50, 50, 25, 25]


def test_every_frequency_gets_whole_cycles_and_balanced_settings():
    for f in series.SCHUMANN + series.FOREIGN + (7.83,):
        slots, cycles = keyed.fit(f, 4.4e-4)
        assert 240 <= slots <= 300 and cycles / f / slots >= 4.4e-4
        p = keyed.make("t", "x", [[0, 1, 2, 3, 4]], [6], 2, 10, 3, f, slots, cycles, 50)
        for job in range(3):
            c, start = np.array(p["cells"][job][0]), p["begin"][job][0]
            a = np.roll(c[:, 1], -start).reshape(cycles, -1)
            assert np.all(a[:, : a.shape[1] // 2] == 1) and np.all(a[:, a.shape[1] // 2:] == 0)
            assert all(((c[:, 1] == x) & (c[:, 0] == e) & (c[:, 2] == b)).sum() == slots * (2 if e else 1) // 12 for x in (0, 1) for e in (0, 1) for b in (0, 1))


def many(test="none", size=0.0, at=(), seed=1):
    out, rng = {}, np.random.default_rng(seed)
    for k, f in enumerate(series.SCHUMANN + series.FOREIGN):
        plan = keyed.make("t", "x", [[10 * g + k for k in range(5)] for g in range(5)], [100, 102, 104], 2, 100, 50 + k, f, *keyed.fit(f, 4.4e-4), 50)
        out[f] = keyed.analyse(plan, [keyed.draw(plan, ideal(plan), j, rng, test if f in at else "none", size) for j in (0, 1)], [0, 1])
    return out


def test_series_verdicts():
    everywhere = series.SCHUMANN + series.FOREIGN
    assert series.summary(many())[0] == "nothing"
    assert series.summary(many("answer", 0.01, (27.3,)))[0] == series.summary(many("late", 0.01, (14.3,)))[0] == "schumann"
    assert series.summary(many("answer", 0.01, everywhere))[0] == "any rhythm"
    assert series.summary(many("answer", 0.01, series.FOREIGN))[0] == "foreign only"
    assert series.summary(many("crosstalk", 0.01, everywhere))[0] == "chip"
    r = many()
    r[14.3] = {"verdict": "no rhythm", "entangled": [], "order": []}
    assert series.summary(r)[0] == "incomplete" and "неверный порядок" in series.report(r)


def test_verdicts():
    assert run()["verdict"] == "nothing heard"
    assert run("answer", 0.01)["verdict"] == run("late", 0.01)["verdict"] == "unexplained"
    assert run("crosstalk", 0.01)["verdict"] == "crosstalk"
    assert run("hum", 0.015)["verdict"] == "hum"
    assert run(turn=False)["verdict"] == "no rhythm"
    assert run(s=0.4)["verdict"] == "no entangled pair"


def test_false_alarms_and_bound():
    p = np.array([run(seed=100 + k, pairs=3)["silent"]["p"] for k in range(200)])
    assert (p < 0.01).sum() <= 7 and p.min() > 1e-5
    r = [run("answer", 0.004, 500 + k, pairs=3)["silent"]["limit"] for k in range(100)]
    assert np.mean(np.array(r) >= 0.004) > 0.88 and np.median(r) < 0.012


def test_records_are_unpacked_from_the_right_end():
    array = np.array([[[0b00000010, 0b00000001]]], dtype=np.uint8)                           # 10 bits: numbers 0 and 9 are set
    assert np.flatnonzero(keyed.unpack(array, 10)[0, 0]).tolist() == [0, 9]


@pytest.mark.parametrize("left, trial, sent", [(80, True, 2), (80, False, 0), (60, True, 0)])
def test_submit_needs_a_good_trial_and_enough_time(tmp_path, monkeypatch, left, trial, sent):
    runtime = pytest.importorskip("qiskit_ibm_runtime")
    plan = small(pairs=1, rounds=242)
    plan["paths"], plan["watchmen"], plan["device"] = [[0, 1, 2, 3, 4]], [6, 8, 10], "ibm_test"
    plan["sha256"] = planning.digest(plan)
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "plan.json").write_text(json.dumps(plan))
    if trial:
        (tmp_path / "t" / "jobs.json").write_text(json.dumps({"trial": {"id": "x", "ok": True, "extra": 1e-6}}))
    calls = []

    class Sampler:
        def __init__(self, mode):
            self.options = SimpleNamespace(execution=SimpleNamespace(), dynamical_decoupling=SimpleNamespace(), twirling=SimpleNamespace())

        def run(self, pubs):
            calls.append((pubs[0][1].shape, pubs[0][2], self.options.execution.rep_delay))
            return SimpleNamespace(job_id=lambda: "id")

    device = program.fake_device("fake_kingston")
    account = SimpleNamespace(instances=lambda: [{"crn": "x", "plan": "open"}], active_instance=lambda: "x", usage=lambda: {"usage_remaining_seconds": left}, backend=lambda name: device)
    monkeypatch.setattr(runtime, "SamplerV2", Sampler)
    monkeypatch.setattr(program, "service", lambda: account)
    monkeypatch.setattr(program, "ROOT", tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: "да")
    monkeypatch.setattr("holo_quant.qhkc_ibm.journal.committed", lambda: None)
    if sent:
        keyed.send("t", False)
        assert calls[0][:2] == ((300, 6), 242)
        length = keyed.build(plan, device.num_qubits)[0].estimate_duration(device.target, unit="s")
        assert abs(1 / (300 * (length + 1e-6 + calls[0][2])) - 7.83) < 0.01
    else:
        with pytest.raises(SystemExit):
            keyed.send("t", False)
    assert len(calls) == sent


def test_circuit_is_native_entangles_on_demand_and_gives_no_channel():
    pytest.importorskip("qiskit_aer")
    from qiskit_ibm_runtime.utils.utils import is_isa_circuit

    device = program.fake_device("fake_kingston")
    cost, edges = program.errors(device), list(device.coupling_map.get_edges())
    paths = planning.choose_paths(edges, cost, 2)
    plan = keyed.make("t", "fake_kingston", paths, keyed.watchmen_for(paths, edges, cost), 1, 10, 1)
    assert not {q for p in paths for q in p} & set(plan["watchmen"])
    c, par = keyed.build(plan, device.num_qubits)
    assert not is_isa_circuit(c, device.target) and set(par) == set(c.parameters)
    for p in (keyed.cells_of(plan), keyed.cells_of(plan, device)):
        b = p.sum(-2)
        assert np.allclose(b[:, :, 0], b[:, :, 1], atol=1e-9)                                # B alone does not depend on a
    assert np.allclose(keyed.cells_of(plan), ideal(plan), atol=1e-6)


def test_result_of_a_sampler_is_read_correctly():
    pytest.importorskip("qiskit_aer")
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime import SamplerV2

    plan = keyed.make("t", "x", [[0, 1, 2, 3, 4]], [5, 6], 1, 10, 3)
    c, par = keyed.build(plan, 7, repeats=3)
    table, take, shots = keyed.values(plan, 0), np.arange(0, 300, 25), 400
    answer = SamplerV2(mode=AerSimulator(seed_simulator=5)).run([(c, keyed.bind(c, par, table[take]), shots)]).result()[0].data
    d = keyed.reduce(plan, {n: getattr(answer, n).array for n in ("b", "a", "before", "after")}, repeats=3)
    assert int(d["runs"]) == 2 * shots and np.all(np.abs(d["ones"] / d["runs"] - 0.5) < 0.09)
    assert np.array_equal(d["after"].min(1), np.array(plan["flips"][0]).T[take]) and np.array_equal(d["after"].min(1), d["after"].max(1)) and not d["before"].any()
    for n, (e, a, b) in zip(d["both"][0], np.array(plan["cells"][0][0])[take]):
        assert np.all(np.abs(n / shots - ideal(plan)[0, e, a, b]) < 0.11)


def test_series_is_sent_in_turn_after_one_trial(tmp_path, monkeypatch):
    runtime = pytest.importorskip("qiskit_ibm_runtime")
    device, calls = program.fake_device("fake_kingston"), []
    monkeypatch.setattr(program, "ROOT", tmp_path)
    for k, (f, name) in enumerate(series.names("t").items()):
        plan = keyed.make(name, "ibm_test", [[0, 1, 2, 3, 4]], [6, 8, 10], 2, 50, k, f, *keyed.fit(f, 4.4e-4), 50)
        keyed.store(plan)

    class Sampler:
        def __init__(self, mode):
            self.options = SimpleNamespace(execution=SimpleNamespace(), dynamical_decoupling=SimpleNamespace(), twirling=SimpleNamespace())

        def run(self, pubs):
            calls.append(pubs[0][1].shape[0])
            return SimpleNamespace(job_id=lambda: "id")

    account = SimpleNamespace(instances=lambda: [{"crn": "x", "plan": "open"}], active_instance=lambda: "x", usage=lambda: {"usage_remaining_seconds": 600}, backend=lambda name: device)
    monkeypatch.setattr(runtime, "SamplerV2", Sampler)
    monkeypatch.setattr(program, "service", lambda: account)
    monkeypatch.setattr("builtins.input", lambda _: "да")
    monkeypatch.setattr("holo_quant.qhkc_ibm.journal.committed", lambda: None)
    with pytest.raises(SystemExit):
        series.cmd_submit(SimpleNamespace(name="t"))
    assert not calls
    (tmp_path / "t_14.3" / "jobs.json").write_text(json.dumps({"trial": {"id": "x", "ok": True, "extra": 0.0}}))
    series.cmd_submit(SimpleNamespace(name="t"))
    once = [keyed.fit(f, 4.4e-4)[0] for f in series.SCHUMANN + series.FOREIGN]
    assert calls == once * 2
    with pytest.raises(SystemExit):
        series.cmd_submit(SimpleNamespace(name="t"))
    with pytest.raises(SystemExit):                                                          # nothing is finished
        series.cmd_analyse(SimpleNamespace(name="t"))
