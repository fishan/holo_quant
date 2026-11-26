"""QHKC: keys, physical operations, simulators, back-action and the exact no-signalling control."""
import math

import numpy as np
import pytest

from holo_quant.quantum.bases import MeasurementBasis
from holo_quant.quantum.linalg import partial_trace
from holo_quant.quantum.state import QuantumState
from holo_quant.qhkc.exact import marginal, no_signalling_check, sequence_law, total_variation
from holo_quant.qhkc.keys import chip_sequence, make_keys
from holo_quant.qhkc.model import (PhysicsConfig, joint_table, make_program, program_constant, program_idle,
                                   program_random, program_switching, program_window, simulate)
from holo_quant.qhkc.operations import (ALICE_FAMILIES, SENSITIVITY_FAMILIES, bob_measurements, chip_instruments,
                                        projective, source_state, weak)
from holo_quant.qhkc.view import Protocol
from holo_quant.rng import RngStreams

from _helpers import within_sigma

KEYS = make_keys(1, 64)
P = Protocol(KEYS, 512)
SOURCES = [{"source": "phi_plus"}, {"source": "partial", "alpha": 0.3}, {"source": "phi_plus", "werner_p": 0.3}]


# ------------------------------------------------------------------ keys
def test_keys_are_reproducible_independent_and_balanced():
    a, b = make_keys(1, 256), make_keys(1, 256)
    assert np.array_equal(a.k0, b.k0) and np.array_equal(a.k1, b.k1) and a.fingerprint() == b.fingerprint()
    c = make_keys(2, 256)
    assert not np.array_equal(a.k0, c.k0)
    for k in (a.k0, a.k1):
        assert k.sum() == 0 and set(np.unique(k)) == {-1, 1} and not k.flags.writeable
    assert abs(a.cross_correlation()) <= 2 / math.sqrt(256)
    # many seeds: K0 and K1 behave as independent sequences (mean cross-correlation ~ 0)
    xc = [make_keys(s, 256, max_cross=1.0).cross_correlation() for s in range(200)]
    assert abs(np.mean(xc)) < 4 * np.std(xc) / math.sqrt(len(xc)) and 0.03 < np.std(xc) < 0.1
    with pytest.raises(ValueError):
        chip_sequence(1, "K0", 7)
    with pytest.raises(ValueError):
        KEYS.chips(2)


# ------------------------------------------------------------------ operations
def test_alice_instruments_are_local_trace_preserving_and_separate_from_sensitivity_controls():
    for fam in ALICE_FAMILIES:
        for ins in chip_instruments(fam):
            assert ins.qubit == 0 and ins.completeness_error() < 1e-12, (fam, ins.name)
    for fam in SENSITIVITY_FAMILIES:
        assert all(i.qubit == 1 for i in chip_instruments(fam, sensitivity=True))
        with pytest.raises(ValueError):
            chip_instruments(fam)                      # never available as Alice's operation
    w1, pr = weak("w", "Z", 1.0), projective("p", "Z")
    assert all(np.allclose(a[0], b[0]) for a, b in zip(w1.outcomes, pr.outcomes))
    rho = source_state("partial", alpha=0.3)
    rb = partial_trace(np.asarray(rho), keep=1)
    assert np.isclose(np.trace(rb @ np.diag([1, -1])).real, math.cos(0.6))


def test_joint_table_matches_the_stage1_quantum_core():
    rho = source_state("phi_plus", werner_p=0.2)
    alice = chip_instruments("projective")              # idle, Z, X
    bob = bob_measurements(("X", "Y", "Z"))
    table = joint_table(rho, alice, bob)
    state = QuantumState(np.array(rho))
    for j, basis_a in ((1, "Z"), (2, "X")):
        for beta, basis_b in enumerate(("X", "Y", "Z")):
            ref = state.joint_probabilities(MeasurementBasis.preset(basis_a), MeasurementBasis.preset(basis_b))
            assert np.allclose(table[j, beta], ref, atol=1e-12)
    assert np.allclose(table.sum(axis=(2, 3)), 1.0)


# ------------------------------------------------------------------ simulators
def test_programs_of_the_scenarios():
    idle, c1, c2 = program_idle(P), program_constant(P, 0), program_constant(P, 1)
    assert not idle.active.any() and (idle.chip == 0).all()
    assert np.array_equal(c1.chip, np.tile(KEYS.k0, P.n_frames)) and np.array_equal(c2.chip, np.tile(KEYS.k1, P.n_frames))
    sw = program_switching(P, (0, 1))
    assert list(sw.symbols) == [0, 1] * (P.n_frames // 2)
    w = program_window(P, 1, 100, 300)
    assert w.active.sum() == 200 and w.active[100] and not w.active[99] and not w.active[300]
    r = program_random(P, np.random.default_rng(0))
    assert set(np.unique(r.symbols)) <= {0, 1}
    with pytest.raises(ValueError):
        make_program(P, "x", [0] * (P.n_frames + 1))


def test_pair_stream_reproduces_bell_correlations_and_bob_marginals():
    cfg = PhysicsConfig(family="projective", bob_schedule="fixed:Z")
    rec = simulate(Protocol(KEYS, 4096), program_constant(Protocol(KEYS, 4096), 0), cfg, RngStreams(5101).child("t"))
    a, b, chip = rec.hidden.alice_outcome, rec.bob.outcome, rec.hidden.program.chip
    z = chip > 0                                         # Alice measured Z: phi_plus is perfectly correlated in Z-Z
    assert np.all(a[z] == b[z])
    x = chip < 0                                         # Alice measured X: uncorrelated with Bob's Z
    assert within_sigma(float(np.mean(a[x] * b[x])), 0.0, int(x.sum()), kind="mean")
    assert within_sigma(float(np.mean(b == 1)), 0.5, len(b))


@pytest.mark.parametrize("family", list(ALICE_FAMILIES))
def test_bob_frequencies_do_not_depend_on_alice_statistically(family):
    """Per (Alice instrument, Bob basis) cell, Bob's frequency of +1 equals Tr(rho_B Pi_+) (stage-1 core)."""
    protocol = Protocol(KEYS, 8192)
    rho = source_state("partial", alpha=0.3)
    rb = QuantumState(np.array(rho)).reduced(1)
    for order in ("alice_first", "bob_first"):
        cfg = PhysicsConfig(family=family, source="partial", alpha=0.3, order=order)
        rec = simulate(protocol, program_random(protocol, np.random.default_rng(1)), cfg, RngStreams(5102).child(family))
        for j in (1, 2):
            for i, basis in enumerate(protocol.bob_bases):
                m = (rec.hidden.instrument == j) & (rec.bob.basis == i)
                p = float(np.trace(rb @ MeasurementBasis.preset(basis).projectors()[0]).real)
                assert within_sigma(float(np.mean(rec.bob.outcome[m] == 1)), p, int(m.sum())), (family, order, basis)


def test_register_back_action_of_bob_measurements():
    protocol = Protocol(KEYS, 1024)
    proj = PhysicsConfig(model="register", bob_eta=1.0, bob_schedule="fixed:Z", family="rotation")
    rec = simulate(protocol, program_constant(protocol, 0), proj, RngStreams(5103).child("p"))
    assert len(set(rec.bob.outcome.tolist())) == 1       # projective collapse persists; Alice's ops cannot undo it
    weak_cfg = PhysicsConfig(model="register", bob_eta=0.5, bob_schedule="fixed:Z", family="rotation")
    late = [abs(simulate(protocol, program_constant(protocol, 0), weak_cfg, RngStreams(5103).child(str(i))).bob.outcome[512:].mean())
            for i in range(8)]
    assert np.mean(late) > 0.3                           # weak monitoring purifies Bob's qubit (back-action)
    fresh = PhysicsConfig(model="register", bob_eta=1.0, refresh=1, bob_schedule="fixed:Z")
    rec = simulate(protocol, program_constant(protocol, 0), fresh, RngStreams(5103).child("f"))
    assert within_sigma(float(np.mean(rec.bob.outcome == 1)), 0.5, len(rec.bob.outcome))


def test_register_with_refresh_1_equals_the_pair_stream_exactly():
    rho = source_state("phi_plus", werner_p=0.1)
    alice = chip_instruments("weak")
    bob = bob_measurements(("X", "Y", "Z"))
    steps_a = [alice[i] for i in (1, 2, 2, 1)]
    steps_b = [bob[i] for i in (2, 0, 1, 2)]
    probs, a_lab, b_lab = sequence_law(rho, steps_a, steps_b, refresh=1)
    law = marginal(probs, np.concatenate([a_lab, b_lab], axis=1))
    table = joint_table(rho, alice, bob)
    for (a0, a1, a2, a3, b0, b1, b2, b3), p in law.items():
        ref = np.prod([table[j, beta, k, b] for j, beta, k, b in zip((1, 2, 2, 1), (2, 0, 1, 2), (a0, a1, a2, a3), (b0, b1, b2, b3))])
        assert abs(p - ref) < 1e-12


# ------------------------------------------------------------------ exact no-signalling
@pytest.mark.parametrize("family", list(ALICE_FAMILIES))
def test_exact_no_signalling_for_every_family_model_order_and_source(family):
    for src in SOURCES:
        for model, kw in (("pair_stream", {}), ("register", {"bob_eta": 0.3}), ("register", {"bob_eta": 1.0, "refresh": 3})):
            for order in ("alice_first", "bob_first"):
                r = no_signalling_check(PhysicsConfig(model=model, family=family, order=order, **kw, **src), P, 5)
                assert r["bob_law_max_tv"] < 1e-12, (family, src, model, kw, order)
                assert r["bob_marginal_max_shift"] < 1e-12
                assert abs(r["probability_total"] - 1) < 1e-12


def test_the_key_is_imprinted_in_the_joint_law_only():
    for family in ALICE_FAMILIES:
        r = no_signalling_check(PhysicsConfig(model="register", bob_eta=0.3, family=family), P, 5)
        assert r["joint_law_tv_chip_plus_vs_minus"] > 0.05, family  # visible with Alice's outcomes
        assert r["bob_law_max_tv"] < 1e-12                          # invisible to Bob alone


def test_the_checker_detects_an_operation_on_bobs_qubit():
    for fam in SENSITIVITY_FAMILIES:
        cfg = PhysicsConfig(family=fam, sensitivity=True, source="partial", alpha=0.3)
        r = no_signalling_check(cfg, P, 5)
        assert r["bob_law_max_tv"] > 0.01 and r["bob_marginal_max_shift"] > 0.01, fam


def test_tv_and_marginal_helpers():
    assert total_variation({"a": 0.5, "b": 0.5}, {"a": 1.0}) == 0.5
    probs = np.array([0.25, 0.25, 0.5])
    assert marginal(probs, np.array([[0], [0], [1]])) == {(0,): 0.5, (1,): 0.5}
