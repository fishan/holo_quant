"""QHKC-sim v2, stage S3: outcome trees over time, scenario process tensors, the Alice -> Bob
analyser, controls, sampling and the bridge to the v1 decoders."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from holo_quant.qhkc_sim import channels as ch
from holo_quant.qhkc_sim.analysis import (AliceBobStudy, holevo, mirror, multi_time_signalling, process_tensors,
                                          product_of_marginals)
from holo_quant.qhkc_sim.correlations import mutual_information, trace_distance
from holo_quant.qhkc_sim.dynamics import Hamiltonian, Lindbladian, mark
from holo_quant.qhkc_sim.environment import pseudomode, thermal_relaxation
from holo_quant.qhkc_sim.evolution import (Scenario, average, conditional, histories, history_trajectory, run,
                                           segment_superoperator)
from holo_quant.qhkc_sim.interaction import LocalityError, Protocol, Pulse, exchange, window
from holo_quant.qhkc_sim.measurement import pauli_measurement, weak
from holo_quant.qhkc_sim.models import StandardQM
from holo_quant.qhkc_sim.operators import X, Z
from holo_quant.qhkc_sim.process_tensor import DilatedProcess, predict
from holo_quant.qhkc_sim.sampling import chi2_gof, draw, joint_law, sample, stream
from holo_quant.qhkc_sim.space import Space
from holo_quant.qhkc_sim.states import bell, bloch, fock, partially_entangled, product
from holo_quant.qhkc_sim.studies import s3_alice_bob as s3

NOISE = thermal_relaxation("A", 3.0, 2.0) + thermal_relaxation("B", 2.0, 1.5)


def _scenario(initial=None, **kw):
    protocols = kw.pop("protocols", [Protocol("A", ("A",)), Protocol("B", ("B",))])
    return Scenario(initial or bell(), protocols=protocols, dissipators=kw.pop("dissipators", NOISE), **kw)


def _alice(**kw):
    return Protocol("A", ("A",), **kw)


# --------------------------------------------------------------------------- executor
def test_history_trajectory_matches_histories_and_run():
    scen = _scenario().with_protocol(_alice(operations=[(0.3, pauli_measurement("z"), "A", "mz"),
                                                         (0.6, weak("x", 0.4), "A", "wx")],
                                            pulses=[(Pulse(2.0, 0.1, 0.5, "y", "cosine"), "A")]))
    times = [0.0, 0.3, 0.45, 0.6, 1.0]
    traj = history_trajectory(scen, times)
    ns = run(scen, times)
    for t, br, rho in zip(times, traj, ns.states):
        assert abs(sum(b.probability for b in br) - 1) < 1e-12
        assert trace_distance(average(br), rho) < 1e-12
        exact = histories(scen, t) if t > 0 else br
        assert len(exact) == len(br)
    assert len(traj[0]) == 1 and len(traj[1]) == 2 and len(traj[-1]) == 4


def test_conditional_states_average_to_the_unconditioned_state():
    scen = _scenario().with_protocol(_alice(operations=[(0.2, pauli_measurement("x"), "A", "mx")]))
    br = history_trajectory(scen, [0.0, 0.5])[-1]
    cond = conditional(br, "A")
    mix = sum(p * s.matrix for p, s in cond.values())
    assert trace_distance(mix, average(br).matrix) < 1e-14
    assert set(cond) == {(0,), (1,)}
    assert conditional(br, "B").keys() == {()}


def test_segment_superoperator_equals_nonselective_run():
    scen = _scenario().with_protocol(_alice(operations=[(0.25, pauli_measurement("z"), "A", "mz"),
                                                         (0.5, ch.amplitude_damping(0.3), "A", "ad")]))
    s = segment_superoperator(scen, 0.0, 0.8)
    v = s @ scen.initial.matrix.reshape(-1)
    ref = run(scen, [0.0, 0.8]).states[-1]
    assert np.max(np.abs(v.reshape(4, 4) - ref.matrix)) < 1e-12
    # composition over [0, 0.5) and [0.5, 0.8): events at 0.5 belong to the second segment
    s2 = segment_superoperator(scen, 0.5, 0.8) @ segment_superoperator(scen, 0.0, 0.5)
    assert np.max(np.abs(s2 - s)) < 1e-12


# --------------------------------------------------------------------------- protocols and propagation
def test_local_terms_are_checked_for_locality():
    coef, bps = window(1.0, 0.0, 1.0)
    with pytest.raises(LocalityError):
        _scenario(protocols=[Protocol("A", ("A",), hamiltonian=[(coef, np.kron(X, X), ("A", "B"), bps)])])
    with pytest.raises(LocalityError):
        _scenario(protocols=[Protocol("A", ("A",), dissipators=[(coef, Z, "B", bps)])])


def test_marked_coefficients_are_propagated_exactly():
    """Piecewise-constant marks give one exact exponential per piece; the result equals a fine
    midpoint subdivision of the same unmarked coefficient (which is exact for constants too)."""
    sp = Space.qubits("A")
    v, a, b = 1.7, 0.2, 0.9
    unmarked = lambda t: v if a <= t < b else 0.0                      # noqa: E731
    marked, bps = window(v, a, b)
    p = []
    for coef in (marked, unmarked):
        lind = Lindbladian(Hamiltonian(sp).add(coef, X, "A", bps), [(coef, Z, "A", bps)])
        p.append(lind.propagator(0.0, 1.3, max_step=1e-3))
    assert np.max(np.abs(p[0] - p[1])) < 1e-11
    marked_lind = Lindbladian(Hamiltonian(sp).add(marked, X, "A", bps))
    assert len(marked_lind._segments(0.0, 1.3, 1e-3)) == 3
    smooth = mark(lambda t: math.sin(t) if 0.2 <= t < 0.9 else 0.0, support=(0.2, 0.9))
    assert len(Lindbladian(Hamiltonian(sp).add(smooth, X, "A", (0.2, 0.9)))._segments(0.0, 1.3, 0.1)) == 9


# --------------------------------------------------------------------------- process tensors from scenarios
def test_scenario_process_tensor_link_product_and_multi_time_no_signalling():
    scen = _scenario()
    times = [0.0, 0.4, 0.8]
    choices = {"idle": _alice(), "mz": _alice(operations=[(0.2, pauli_measurement("z"), "A", "mz")]),
               "late_mx": _alice(operations=[(0.5, pauli_measurement("x"), "A", "mx")]),
               "pulse": _alice(pulses=[(Pulse(3.0, 0.1, 0.5, "x"), "A")])}
    proc = DilatedProcess.from_scenario(scen.with_protocol(choices["late_mx"]), "B", times)
    ints = [ch.unitary(X @ Z, "XZ"), ch.amplitude_damping(0.4)]
    assert trace_distance(predict(proc.choi(), ints), proc.output(ints)) < 1e-12
    dist = multi_time_signalling(process_tensors(scen, choices, "B", times), "idle")
    assert max(dist.values()) < 1e-12
    coupled = _scenario(couplings=[exchange(0.8, "A", "B", "xy")])
    dist = multi_time_signalling(process_tensors(coupled, choices, "B", times), "idle")
    assert dist["pulse"] > 1e-2
    with pytest.raises(ValueError):
        process_tensors(scen, {"bob": Protocol("B", ("B",))}, "B", times)


# --------------------------------------------------------------------------- analyser
def test_analyser_separates_joint_local_and_record_quantities():
    acts = {"idle": _alice(), "mz": _alice(operations=[(0.2, pauli_measurement("z"), "A", "mz")]),
            "pulse": _alice(pulses=[(Pulse(math.pi, 0.1, 0.5, "x"), "A")])}
    st = AliceBobStudy(_scenario(dissipators=()), acts, reference="idle", times=[0.0, 0.3, 0.7])
    res = st.analyze()
    mz, pulse, idle = (res["actions"][k]["classification"] for k in ("mz", "pulse", "idle"))
    assert idle["category"] == "no_change"
    for c in (mz, pulse):
        assert c["category"] == "joint_only"
        assert c["max"]["d_bob"] < 1e-12 and c["max"]["observer_tv_max"] < 1e-12
        assert c["flags"]["correlations_changed"] and not c["flags"]["information_without_classical_channel"]
    assert abs(mz["max"]["record_info"] - 1.0) < 1e-9          # Bob's Z result reveals Alice's Z record
    assert abs(mz["max"]["d_ab"] - 0.5) < 1e-12 and mz["max"]["consistency"] < 1e-14
    assert pulse["max"]["record_info"] == 0.0 and abs(pulse["max"]["d_chsh"]) < 1e-9
    assert max(res["holevo_over_actions"]) < 1e-12


def test_analyser_reports_flagged_channels_and_own_actions():
    acts = {"idle": _alice(), "pulse": _alice(pulses=[(Pulse(math.pi, 0.1, 0.5, "x"), "A")])}
    coupled = _scenario(couplings=[exchange(0.7, "A", "B", "xy")])
    c = AliceBobStudy(coupled, acts, reference="idle", times=[0.0, 1.0]).analyze()["actions"]["pulse"]["classification"]
    assert c["category"] == "observer_changed_via_flagged_channel" and c["nonlocal_elements"]
    assert c["max"]["d_bob"] > 1e-2 and c["helstrom_max"] > 0.5
    own = {k: mirror(p, {"A": "B"}, "B") for k, p in acts.items()}
    init = product(bloch((0.6, 0.0, 0.8), "A"), bloch((0.0, 0.6, 0.8), "B"))
    c = AliceBobStudy(_scenario(init), own, reference="idle", times=[0.0, 1.0],
                      observer="B").analyze()["actions"]["pulse"]["classification"]
    assert c["category"] == "observer_own_action" and c["max"]["d_bob"] > 0.1


def test_mirror_maps_every_part_of_a_protocol():
    coef, bps = window(1.0, 0.0, 1.0)
    p = Protocol("A", ("A", "MA"), pulses=[(Pulse(1.0, 0.0, 1.0), "A")], operations=[(0.5, X, "A", "x")],
                 hamiltonian=[(coef, np.kron(X, X), ("A", "MA"), bps)], dissipators=[(coef, Z, "A", bps)])
    m = mirror(p, {"A": "B", "MA": "MB"}, "B")
    assert m.party == "B" and m.subsystems == ("B", "MB")
    assert m.pulses[0][1] == ("B",) and m.operations[0].on == ("B",) and m.operations[0].party == "B"
    assert m.hamiltonian[0][2] == ("B", "MB") and m.dissipators[0][2] == ("B",)
    m.check_locality()


def test_holevo_and_product_control():
    assert abs(holevo([bloch((0, 0, 1)), bloch((0, 0, -1))]) - 1.0) < 1e-12
    assert holevo([bloch((0, 0, 0.3))] * 3) < 1e-12
    rho = partially_entangled(0.4)
    pm = product_of_marginals(rho)
    assert mutual_information(pm, "A", "B") < 1e-12
    assert trace_distance(pm.ptrace("A"), rho.ptrace("A")) < 1e-14


def test_alternative_model_plugs_into_the_analyser():
    """A model is anything with ``branches``; the analyser reports what its trees imply."""

    class Leaky(StandardQM):              # deliberately unphysical test double: Bob's qubit flipped if Alice acted
        name = "test_double"

        def branches(self, scenario, times, *, max_step=1e-2):
            trees = super().branches(scenario, times, max_step=max_step)
            if not scenario.events():
                return trees
            for tree in trees:
                for b in tree:
                    b.state = b.state.apply_unitary(X, "B")
            return trees

    acts = {"idle": _alice(), "x": _alice(operations=[(0.1, X, "A", "x")])}
    init = product(bloch((0, 0, 1), "A"), bloch((0, 0, 1), "B"))
    c = AliceBobStudy(_scenario(init, dissipators=()), acts, reference="idle", times=[0.0, 0.5],
                      model=Leaky()).analyze()["actions"]["x"]["classification"]
    assert c["category"] == "observer_changed_WITHOUT_flagged_channel" and c["max"]["d_bob"] > 0.99


# --------------------------------------------------------------------------- sampling and bridge
def test_sampling_reproducible_and_consistent_with_the_law():
    scen = _scenario(dissipators=()).with_protocol(_alice(operations=[(0.1, pauli_measurement("x"), "A", "mx")]))
    scen = scen.with_protocol(Protocol("B", ("B",), operations=[(0.2, pauli_measurement("x"), "B", "bx")]))
    keys, p = joint_law(histories(scen, 0.3), ["A", "B"])
    assert keys == [((0,), (0,)), ((1,), (1,))] and np.allclose(p, 0.5)
    a = sample(p, 1000, stream(5199, "x"))
    assert np.array_equal(a, sample(p, 1000, stream(5199, "x")))
    assert not np.array_equal(a, sample(p, 1000, stream(5199, "y")))
    q = np.array([0.1, 0.2, 0.3, 0.4])
    idx = sample(q, 40000, stream(5199, "gof"))
    assert chi2_gof(np.bincount(idx, minlength=4), q)["p"] > 1e-4
    assert chi2_gof(np.array([4000, 0, 0, 0]), q)["p"] < 1e-10
    assert np.array_equal(draw(q, np.array([0.0, 0.1, 0.35, 0.999999])), [0, 1, 2, 3])


def test_bridge_keyed_stream_and_decoders():
    from holo_quant.qhkc_sim.bridge import SlotLaw, decode, key_protocol, keyed_series

    proto = key_protocol(5199, 16, 64)
    same = [SlotLaw([((), 0), ((), 1)], np.array([0.5, 0.5]))] * 3
    biased = [SlotLaw([((), 0), ((), 1)], np.array([0.9, 0.1]))] * 3
    out = {}
    for name, laws in (("null", {"plus": same, "minus": same}), ("planted", {"plus": biased, "minus": same})):
        rb, rs = stream(5199, "bob", name), stream(5199, "src", name)
        y = np.repeat([0, 1], 40)
        views = [keyed_series(laws, proto.keys, int(s), 64, rb, rs)[0] for s in y]
        assert views[0].basis_catalog == ("X", "Y", "Z") and len(views[0]) == 64
        out[name] = decode(views, proto, y, s3_kh_config())
    assert out["planted"]["mf_delta"]["auc"]["auc"] > 0.95
    assert abs(out["planted"]["mf_delta"]["auc"]["auc"] - out["planted"]["kh_delta"]["auc"]["auc"]) < 0.05
    assert 0.3 < out["null"]["mf_delta"]["auc"]["auc"] < 0.7


def s3_kh_config():
    from holo_quant.qhkc_sim.bridge import KeyHoloCubeConfig

    return KeyHoloCubeConfig(dimension=2048)


# --------------------------------------------------------------------------- study runner
def test_runner_config_actions_and_seed_guard(tmp_path):
    cfg = s3.load_config(s3.ROOT / "configs" / "qhkc_sim_s3.json")
    ids = [p["id"] for p in cfg["predictions"]]
    assert ids == [f"P{i}" for i in range(1, 10)]
    acts = s3.alice_actions(cfg)
    assert len(acts) == 20 and "idle" in acts
    scen = s3.base_scenario(cfg, bell(), "noisy")
    for p in acts.values():
        scen.with_protocol(p)              # locality checked for every catalogue action
    bad = dict(cfg, seeds=[20261125])
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        s3.load_config(path)


def test_runner_refuses_to_overwrite(tmp_path):
    (tmp_path / "s3_results.json").write_text("{}", encoding="utf-8")
    assert s3.main(["--config", str(s3.ROOT / "configs" / "qhkc_sim_s3.json"), "--out", str(tmp_path), "--only", "E2"]) == 2


def test_fock_mode_with_pseudomode_bob_process_is_choice_independent():
    """Bob with his own non-Markovian mode: memory > 0, yet his process tensor ignores Alice."""
    init = product(bell(), fock("MB", 1, 0))
    scen = Scenario(init, protocols=[Protocol("A", ("A",)), Protocol("B", ("B", "MB"))],
                    environments=[pseudomode("B", "MB", 1.0, 0.2)])
    choices = {"idle": _alice(), "mz": _alice(operations=[(0.3, pauli_measurement("z"), "A", "mz")])}
    tens = process_tensors(scen, choices, "B", [0.0, 1.0, 2.0])
    assert max(multi_time_signalling(tens, "idle").values()) < 1e-12
