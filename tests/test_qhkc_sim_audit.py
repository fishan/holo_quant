"""Audit tests (2026-12): no unauthorised channels between Alice and Bob, and positive controls that work.

Each "no channel" test is paired with a control showing that the same check DOES fire when a channel
is present -- otherwise a passing test could just mean the check is blind.
"""
import json
import math

import numpy as np
import pytest

from holo_quant.qhkc_sim.analysis import AliceBobStudy
from holo_quant.qhkc_sim.bridge import SlotLaw, key_protocol, keyed_series
from holo_quant.qhkc_sim.categories import ENTANGLEMENT_ONLY, EXPLICIT_CHANNEL, PHYSICAL_INTERACTION, category_of
from holo_quant.qhkc_sim.channels import Channel
from holo_quant.qhkc_sim.correlations import trace_distance
from holo_quant.qhkc_sim.evolution import Scenario, average
from holo_quant.qhkc_sim.export import make_package, read_package, write_package
from holo_quant.qhkc_sim.interaction import Protocol, exchange
from holo_quant.qhkc_sim.measurement import pauli_measurement
from holo_quant.qhkc_sim.models import StandardQM
from holo_quant.qhkc_sim.models.collapse import CollapseModel
from holo_quant.qhkc_sim.models.gpt import pr_box, signalling_box
from holo_quant.qhkc_sim.models.hidden_variable import TonerBacon
from holo_quant.qhkc_sim.models.nonlinear import NonlinearQM
from holo_quant.qhkc_sim.operators import X, Z
from holo_quant.qhkc_sim.sampling import chi2_gof
from holo_quant.qhkc_sim.states import bell
from holo_quant.qhkc_sim.studies import audit, s3_alice_bob as s3


def _pair(**kw):
    return Scenario(bell(), protocols=[Protocol("A", ("A",)), Protocol("B", ("B",))], **kw)


# --------------------------------------------------------------------------- scenario channels from the dynamics
def test_unlabelled_joint_terms_are_detected_from_the_dynamics():
    assert _pair().nonlocal_elements() == [] and category_of(_pair().channels()) == ENTANGLEMENT_ONLY
    zz = np.kron(Z, Z)
    hidden_h = _pair(hamiltonian=[(0.3, zz, ("A", "B"))])
    hidden_d = _pair(dissipators=[(0.2, np.kron(X, X), ("A", "B"))])
    for sc in (hidden_h, hidden_d):                   # control: the check fires on unlabelled A-B terms
        assert any(e.startswith("unlabelled:") for e in sc.nonlocal_elements())
        assert category_of(sc.channels()) == PHYSICAL_INTERACTION
    labelled = _pair(couplings=[exchange(0.5, "A", "B", "xy")])
    assert [e.startswith("exchange_xy") for e in labelled.nonlocal_elements()] == [True]
    assert category_of(labelled.channels()) == PHYSICAL_INTERACTION


def test_unlabelled_term_changes_the_analyser_category():
    # an A-B term hidden in the base Hamiltonian: before the audit the analyser would have reported
    # "observer_changed_WITHOUT_flagged_channel"; now the path is found from the dynamics
    from holo_quant.qhkc_sim.states import bloch, product

    acts = {"idle": Protocol("A", ("A",)), "x": Protocol("A", ("A",), operations=[(0.0, X, "A", "x")])}
    init = product(bloch((0, 0, 1), "A"), bloch((1, 0, 0), "B"))
    sc = Scenario(init, protocols=[Protocol("A", ("A",)), Protocol("B", ("B",))],
                  hamiltonian=[(0.5, np.kron(Z, Z), ("A", "B"))])
    c = AliceBobStudy(sc, acts, reference="idle", times=[0.0, 1.0]).analyze()["actions"]["x"]["classification"]
    assert c["max"]["d_bob"] > 0.1
    assert c["category"] == "observer_changed_via_flagged_channel" and c["experiment_category"] == 2
    assert any(e.startswith("unlabelled:hamiltonian[0]") for e in c["nonlocal_elements"])


def test_all_s3_and_s6_scenarios_have_only_labelled_connections():
    cfg = audit.load_config(audit.ROOT / "configs" / "qhkc_sim_audit.json")
    fam = audit.s3_scenarios(cfg["_s3"])
    assert len(fam) >= 30
    for name, (sc, expected) in fam.items():
        assert not [e for e in sc.nonlocal_elements() if e.startswith("unlabelled:")], name
        assert category_of(sc.channels()) == expected, name


# --------------------------------------------------------------------------- model channels and categories
def test_model_categories():
    assert StandardQM().category == ENTANGLEMENT_ONLY
    assert CollapseModel({"A": 0.5}).category == ENTANGLEMENT_ONLY
    assert NonlinearQM(0.3, rule="reduced").category == ENTANGLEMENT_ONLY
    nb = NonlinearQM(0.3, rule="branchwise")
    assert nb.category == EXPLICIT_CHANNEL and nb.channels[0].kind == "remote_state_reduction"
    tb = TonerBacon(0.6)
    assert tb.category == EXPLICIT_CHANNEL and tb.channels[0].kind == "classical_bit" and tb.channels[0].direction == "A->B"
    assert TonerBacon(0.6, communicate=False).category == ENTANGLEMENT_ONLY
    assert category_of(signalling_box(1.0).channels) == EXPLICIT_CHANNEL
    d = pr_box().describe()
    assert d["category"] == ENTANGLEMENT_ONLY and d["bell_violation"] and d["signalling_a_to_b"] < 1e-12
    s = signalling_box(1.0).describe()
    assert not s["bell_violation"] and abs(s["signalling_a_to_b"] - 1) < 1e-12      # signals without violating CHSH


# --------------------------------------------------------------------------- Toner-Bacon: the signal is the bit
@pytest.mark.parametrize("delta", [0.0, 0.6, 1.0])
def test_toner_bacon_bob_outputs_do_not_depend_on_alice_without_the_bit(delta):
    axes = [(0, 0, 1), (1, 0, 0), (1, 1, 1)]
    b = (1, 0, 1)

    def bob(comm, a):
        return TonerBacon(delta, communicate=comm).outcomes(a, b, 20000, np.random.default_rng(7))[1]

    cut = [bob(False, a) for a in axes]
    assert all(np.array_equal(cut[0], x) for x in cut[1:])           # bit-for-bit: no path from a to B
    with_bit = [bob(True, a) for a in axes]
    assert not all(np.array_equal(with_bit[0], x) for x in with_bit[1:])   # control: the bit is a path


def test_toner_bacon_positive_control_signals_only_with_the_bit():
    rng = lambda: np.random.default_rng(11)                                      # noqa: E731
    a1, a2, b = (0, 0, 1), (1, 0, 0), (0, 0, 1)
    m = lambda comm, a: TonerBacon(1.0, communicate=comm).outcomes(a, b, 200000, rng())[1].mean()   # noqa: E731
    assert abs(m(True, a1) - m(True, a2)) > 0.1
    assert m(False, a1) == m(False, a2)


# --------------------------------------------------------------------------- record generator
def _laws(bob_plus_minus: float):
    plus = SlotLaw([((0,), 0), ((0,), 1), ((1,), 0), ((1,), 1)], np.array([0.4, 0.1, 0.1, 0.4]))    # Alice records
    minus = SlotLaw([((), 0), ((), 1)], np.array([bob_plus_minus, 1 - bob_plus_minus]))
    return {"plus": [plus] * 3, "minus": [minus] * 3}


def _two_symbols(laws, sampler):
    keys = key_protocol(5160, 16, 64).keys
    g = [(np.random.default_rng(1), np.random.default_rng(2)) for _ in (0, 1)]
    return [keyed_series(laws, keys, y, 64, *g[y], sampler=sampler) for y in (0, 1)]


def test_bob_first_records_are_independent_of_the_key_when_physics_is():
    (v0, _), (v1, _) = _two_symbols(_laws(0.5), "bob_first")
    assert np.array_equal(v0.outcome, v1.outcome) and np.array_equal(v0.basis, v1.basis)
    (w0, _), (w1, _) = _two_symbols(_laws(0.9), "bob_first")         # positive control: Bob's marginal differs
    assert not np.array_equal(w0.outcome, w1.outcome)


def test_old_joint_sampler_leaks_the_key_through_the_realisation():
    (v0, _), (v1, _) = _two_symbols(_laws(0.5), "joint_v1")          # same physics, different realisations
    assert not np.array_equal(v0.outcome, v1.outcome)


def test_bob_first_reproduces_the_joint_law():
    laws = _laws(0.5)
    keys = key_protocol(5160, 16, 256).keys
    rb, rs = np.random.default_rng(3), np.random.default_rng(4)
    counts = {k: np.zeros(len(laws[k][0].p)) for k in ("plus", "minus")}
    for y in (0, 1) * 40:
        _, aud = keyed_series(laws, keys, y, 256, rb, rs)
        for k in counts:
            counts[k] += np.bincount(aud["index"][aud["action"] == k], minlength=len(counts[k]))
    assert all(chi2_gof(counts[k], laws[k][0].p)["p"] > 1e-3 for k in counts)
    with pytest.raises(ValueError):
        keyed_series(laws, keys, 0, 8, rb, rs, sampler="other")


# --------------------------------------------------------------------------- export: hidden metadata
def test_export_v2_hides_metadata_from_bob_side_reads(tmp_path):
    arrays = {"bob/outcome": np.array([[1, -1]], dtype=np.int8), "truth/symbol": np.array([1], dtype=np.uint8)}
    write_package(make_package(arrays, {"keys": "agreed"}, hidden_meta={"seed": 5160, "condition": {"positive_control": True}}),
                  tmp_path / "pkg_00")
    bob = read_package(tmp_path / "pkg_00", groups=("bob",))
    assert set(bob["arrays"]) == {"bob/outcome"} and "hidden_meta" not in bob["manifest"]
    assert "5160" not in json.dumps(bob["manifest"])
    assert read_package(tmp_path / "pkg_00", groups=("truth",))["manifest"]["hidden_meta"]["seed"] == 5160
    write_package(make_package(arrays, {"seed": 5160}), tmp_path / "old")        # format v1: flagged as legacy
    assert read_package(tmp_path / "old", groups=("bob",))["manifest"]["legacy_meta_not_separated"]


# --------------------------------------------------------------------------- nonlinear: branch decomposition
def test_branchwise_signal_depends_on_the_branch_decomposition_not_on_rho_ab():
    s = 1 / math.sqrt(2)
    meas = pauli_measurement((s, 0, s))
    chan = Channel([k for b in meas.branches for k in b.kraus], "no record")
    acts = {"idle": Protocol("A", ("A",)), "m": Protocol("A", ("A",), operations=[(0.0, meas, "A", "m")]),
            "c": Protocol("A", ("A",), operations=[(0.0, chan, "A", "c")])}
    sc = _pair()
    rho = {n: average(StandardQM().branches(sc.with_protocol(p), [0.0])[-1]).matrix for n, p in acts.items()}
    assert trace_distance(rho["m"], rho["c"]) < 1e-12                 # identical joint state

    def d_bob(model, n):
        t = {k: model.branches(sc.with_protocol(acts[k]), [0.0, 1.0])[-1] for k in ("idle", n)}
        return trace_distance(average(t[n]).ptrace("B").matrix, average(t["idle"]).ptrace("B").matrix)

    nb = NonlinearQM(0.3, rule="branchwise")
    assert abs(d_bob(nb, "m") - abs(math.sin(math.pi / 4) * math.sin(0.6 * math.cos(math.pi / 4))) / 2) < 1e-9
    assert d_bob(nb, "c") < 1e-12                                     # same rho_AB, one branch: no signal
    for model in (StandardQM(), NonlinearQM(0.3, rule="reduced")):
        assert d_bob(model, "m") < 1e-12 and d_bob(model, "c") < 1e-12


# --------------------------------------------------------------------------- positive controls of the analyser
def test_physical_coupling_positive_control_is_detected_and_flagged():
    acts = {"idle": Protocol("A", ("A",)), "x": Protocol("A", ("A",), operations=[(0.0, X, "A", "x")])}
    from holo_quant.qhkc_sim.states import bloch, product

    init = product(bloch((0, 0, 1), "A"), bloch((1, 0, 0), "B"))
    sc = Scenario(init, protocols=[Protocol("A", ("A",)), Protocol("B", ("B",))], couplings=[exchange(0.5, "A", "B", "zz")])
    c = AliceBobStudy(sc, acts, reference="idle", times=[0.0, 1.0]).analyze()["actions"]["x"]["classification"]
    assert c["category"] == "observer_changed_via_flagged_channel" and c["max"]["d_bob"] > 0.1 and c["experiment_category"] == 2


def test_audit_config_seed_guard(tmp_path):
    cfg = json.loads((audit.ROOT / "configs" / "qhkc_sim_audit.json").read_text(encoding="utf-8"))
    cfg["seeds_e6_rerun"] = [20261125]
    p = tmp_path / "c.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        audit.load_config(p)
    assert s3.RESERVED_SEEDS


# --------------------------------------------------------------------------- audit part B
def test_bob_first_records_do_not_depend_on_the_source_stream():
    laws = _laws(0.7)
    keys = key_protocol(5160, 16, 64).keys
    for y in (0, 1):
        a, _ = keyed_series(laws, keys, y, 64, np.random.default_rng(1), np.random.default_rng(2))
        b, _ = keyed_series(laws, keys, y, 64, np.random.default_rng(1), np.random.default_rng(99))
        assert np.array_equal(a.outcome, b.outcome)
        c, _ = keyed_series(laws, keys, y, 64, np.random.default_rng(1), np.random.default_rng(2), sampler="joint_v1")
        d, _ = keyed_series(laws, keys, y, 64, np.random.default_rng(1), np.random.default_rng(99), sampler="joint_v1")
        assert not np.array_equal(c.outcome, d.outcome)          # control: the old sampler used the shared variable


def test_split_package_keeps_hidden_data_out_of_the_public_directory(tmp_path):
    from holo_quant.qhkc_sim.export import write_split_package
    from holo_quant.qhkc_sim.studies.audit_b import disclosure

    arrays = {"bob/outcome": np.array([[1, -1]], dtype=np.int8), "alice_hidden/action": np.array([[1, 0]]),
              "truth/symbol": np.array([1], dtype=np.uint8)}
    pkg = make_package(arrays, {"keys": "agreed"}, hidden_meta={"seed": 5170, "condition": {"positive_control": True}})
    write_split_package(pkg, tmp_path / "public" / "pkg_00", tmp_path / "hidden" / "pkg_00")
    d = disclosure(tmp_path / "public")
    assert d["files_with_hidden_meta"] == 0 and d["npz_with_hidden_arrays"] == 0 and d["manifests_listing_hidden_arrays"] == 0
    assert not d["hidden_keys_in_public_part"] and d["names_opaque"]
    assert "5170" not in (tmp_path / "public" / "pkg_00.json").read_text(encoding="utf-8")
    h = read_package(tmp_path / "hidden" / "pkg_00", groups=("alice_hidden", "truth"))
    assert h["manifest"]["hidden_meta"]["seed"] == 5170 and set(h["arrays"]) == {"alice_hidden/action", "truth/symbol"}
    # control: a v2 package on disk does contain the hidden data (protection by the reader only)
    write_package(pkg, tmp_path / "v2" / "pkg_00")
    d2 = disclosure(tmp_path / "v2")
    assert d2["files_with_hidden_meta"] == 1 and d2["npz_with_hidden_arrays"] == 1
    assert d2["api_hidden_meta_returned"] == 0 and d2["api_non_bob_entries"] == 0
