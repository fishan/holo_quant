"""Journal of an experiment: complete, tamper-evident, without private data."""
import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest

from holo_quant.qhkc_ibm import __main__ as program, journal, keyed, partial


def test_changes_are_noticed(tmp_path):
    (tmp_path / "raw.npz").write_bytes(b"1")
    journal.write(tmp_path, "plan", x=np.float64(1.5), y=np.arange(3))
    journal.write(tmp_path, "received", ["raw.npz"], job="0")
    assert journal.check(tmp_path) == [] and journal.lines(tmp_path)[0]["facts"] == {"x": 1.5, "y": [0, 1, 2]}
    (tmp_path / "raw.npz").write_bytes(b"2")
    assert journal.check(tmp_path) == ["файл raw.npz изменён"]
    with pytest.raises(SystemExit):
        journal.export(tmp_path, tmp_path / "out")
    (tmp_path / "raw.npz").write_bytes(b"1")
    f = tmp_path / journal.NAME
    good = f.read_text(encoding="utf-8")
    f.write_text(good.replace('"x": 1.5', '"x": 1.6'), encoding="utf-8", newline="\n")
    assert journal.check(tmp_path)
    f.write_text(good.splitlines()[1] + "\n", encoding="utf-8", newline="\n")                 # a line taken out
    assert journal.check(tmp_path)
    assert journal.check(tmp_path / "nothing") == ["журнала нет"]


def test_nothing_is_sent_before_the_rules_are_committed(monkeypatch):
    monkeypatch.setattr(journal, "code", lambda: {"commit": "x", "changed": ["partial.py"]})
    monkeypatch.setattr(program, "service", lambda: pytest.fail("the account must not be opened"))
    with pytest.raises(SystemExit, match="git"):
        keyed.allowed(1.0, 1, "x")


def test_a_failure_at_ibm_does_not_stop_the_journal(tmp_path):
    def broken():
        raise OSError("secret address")

    journal.received(tmp_path, "0", SimpleNamespace(properties=broken), [])
    assert journal.lines(tmp_path)[0]["facts"]["not recorded"] == "OSError" and "secret" not in (tmp_path / journal.NAME).read_text(encoding="utf-8")


def test_whole_way_of_the_fifth_experiment(tmp_path, monkeypatch):
    runtime = pytest.importorskip("qiskit_ibm_runtime")
    pytest.importorskip("qiskit_aer")
    from qiskit import qpy

    device, rounds = program.fake_device("fake_kingston"), 12
    monkeypatch.setattr(program, "ROOT", tmp_path)
    monkeypatch.setattr(journal, "committed", lambda: None)
    plan = partial.make("t", "ibm_test", [[0, 1, 2, 3, 4], [20, 21, 22, 23, 24], [40, 41, 42, 43, 44]], 1, rounds, 3)
    plan["job_seconds"] = 5.0
    plan["sha256"] = partial.planning.digest(plan)
    keyed.store(plan)
    sent, rng = [], np.random.default_rng(4)

    class Job:
        def job_id(self):
            return "SECRET-JOB"

        def status(self):
            return "DONE"

        def usage(self):
            return 5

        def metrics(self):
            return {"circuits_execution_time_ns": 3e9, "usage": {"quantum_seconds": 5}, "caller": "SECRET-CALLER", "timestamps": {"running": "2026-12-26T00:00:00Z"}}

        def properties(self):
            return device.properties()

        def result(self):
            pairs = len(plan["paths"])
            k, birth, last = np.array(plan["kind"][0]).T
            q = np.array(plan["links"])[k]
            one = rng.random((partial.SLOTS, rounds, pairs, partial.REPEATS)) < q[:, None, None, None]
            a, b = one[..., -1].copy(), one
            across = last != birth                                                             # perpendicular to the position of birth: equal with probability 1/2 + sqrt(q (1 - q))
            b[across, ..., -1] = rng.random((across.sum(), rounds, pairs)) < 0.5
            same = rng.random((across.sum(), rounds, pairs)) < 0.5 + np.sqrt(q * (1 - q))[across][:, None, None]
            a[across] = np.where(same, b[across][..., -1], ~b[across][..., -1])

            def pack(x):                                                                       # bit 0 of the register is the last bit of the last byte
                x = x.reshape(*x.shape[:2], -1)
                full = np.zeros((*x.shape[:2], -(-x.shape[2] // 8) * 8), bool)
                full[..., :x.shape[2]] = x
                return np.packbits(full[..., ::-1], axis=-1)

            data = SimpleNamespace(b=SimpleNamespace(array=pack(b)), a=SimpleNamespace(array=pack(a)))
            return type("R", (list,), {"metadata": {}})([SimpleNamespace(data=data)])

    class Sampler:
        def __init__(self, mode):
            self.options = SimpleNamespace(execution=SimpleNamespace(), dynamical_decoupling=SimpleNamespace(), twirling=SimpleNamespace())

        def run(self, pubs):
            sent.append(pubs[0])
            return Job()

    account = SimpleNamespace(instances=lambda: [{"crn": "SECRET-CRN", "plan": "open"}], active_instance=lambda: "SECRET-CRN", usage=lambda: {"usage_remaining_seconds": 8}, backend=lambda name: device, job=lambda i: Job())
    monkeypatch.setattr(runtime, "SamplerV2", Sampler)
    monkeypatch.setattr(program, "service", lambda: account)
    monkeypatch.setattr("builtins.input", lambda _: "да")
    name = SimpleNamespace(name="t")
    partial.cmd_submit(name)
    partial.cmd_fetch(name)
    partial.cmd_analyse(name)
    folder = tmp_path / "t"
    assert [x["event"] for x in journal.lines(folder)] == ["plan", "sending", "sent", "received", "result"] and journal.check(folder) == [] and len(sent) == 1
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert result["verdict"] in ("nothing", "no linked pairs") and len(result.get("table", [0] * 12)) == 12

    out = tmp_path / "public"
    names = journal.export(folder, out)
    assert {"plan.json", "circuits_0.qpy.gz", "parameters_0.npz", "calibration_sending_0.json.gz", "calibration_running_0.json.gz", "raw_0.npz", "result.json", "result.txt", "journal.jsonl"} == set(names)
    for f in out.iterdir():
        body = gzip.decompress(f.read_bytes()) if f.suffix == ".gz" else f.read_bytes()
        assert b"SECRET" not in body and str(tmp_path).encode() not in body and "jobs" not in f.name
    with pytest.raises(SystemExit) as end:                                                     # anyone can repeat the analysis from the published copy
        partial.cmd_again(SimpleNamespace(name=str(out)))
    assert not end.value.code and journal.check(out) == []
    with gzip.open(out / "circuits_0.qpy.gz") as f:
        assert qpy.load(f)[0].num_clbits == 3 * (partial.REPEATS + 1)
    assert np.load(out / "parameters_0.npz")["values"].shape == (partial.SLOTS, 7 + 2 * 3)
