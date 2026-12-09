"""QHKC-sim v2, stage S1: spaces, states, partial trace, channels (Kraus / Choi / superoperator),
measurements, correlation measures, local statistics under remote operations, compatibility with v1.
Analytic control values are stated next to each check."""
import ast
from math import prod
from pathlib import Path

import numpy as np
import pytest

from holo_quant.qhkc_sim import channels as ch
from holo_quant.qhkc_sim import correlations as co
from holo_quant.qhkc_sim import linalg as la
from holo_quant.qhkc_sim import measurement as ms
from holo_quant.qhkc_sim import states
from holo_quant.qhkc_sim.operators import Z, rotation, swap
from holo_quant.qhkc_sim.space import Space
from holo_quant.qhkc_sim.state import DensityMatrix, StateVector
from holo_quant.rng import RngStreams

ROOT = Path(__file__).resolve().parents[1]
RNG_SEED = 20240


def _rng(k=0):
    return np.random.default_rng(RNG_SEED + k)


def _embed_explicit(op, dims, on_axes):
    """Reference embedding by explicit index arithmetic (independent of linalg.embed)."""
    d = prod(dims)
    sub = [dims[a] for a in on_axes]
    out = np.zeros((d, d), dtype=complex)
    for col in range(d):
        idx = np.unravel_index(col, dims)
        j = np.ravel_multi_index([idx[a] for a in on_axes], sub)
        for i_sub in range(prod(sub)):
            amp = op[i_sub, j]
            if amp == 0:
                continue
            new = list(idx)
            for a, v in zip(on_axes, np.unravel_index(i_sub, sub)):
                new[a] = v
            out[np.ravel_multi_index(new, dims), col] += amp
    return out


# ------------------------------------------------------------------ spaces and tensor contractions
def test_space_construction_and_errors():
    s = Space([("A", 2), ("B", 3), ("C", 2)])
    assert s.dim == 12 and s.axes(("C", "A")) == (2, 0) and s.keep(("C", "A")).names == ("C", "A")
    assert s.without("B") == Space([("A", 2), ("C", 2)]) and s.replace("B", 4).dims == (2, 4, 2)
    assert (Space.qubits("A") + Space.qubits("B")).names == ("A", "B")
    for bad in ([], [("A", 2), ("A", 2)], [("A", 0)], [("", 2)]):
        with pytest.raises(ValueError):
            Space(bad)
    with pytest.raises(KeyError):
        s.index("Z")
    with pytest.raises(ValueError):
        s.axes(("A", "A"))


def test_embedding_and_kraus_application_equal_explicit_index_arithmetic():
    rng = _rng(1)
    s = Space([("A", 2), ("B", 3), ("C", 2)])
    rho = states.random_density(s, rng)
    for on in (("B",), ("C", "A"), ("A", "B"), ("C", "B", "A")):
        d = prod(s.dims_of(on))
        k1 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        big = _embed_explicit(k1, s.dims, s.axes(on))
        assert np.allclose(la.embed(k1, s, on), big, atol=1e-12)
        m, sp = la.apply_kraus(rho.matrix, s, [k1], on)
        assert sp == s and np.allclose(m, big @ rho.matrix @ big.conj().T, atol=1e-12)


def test_partial_trace_matches_explicit_sums_and_v1():
    rng = _rng(2)
    s = Space([("A", 2), ("B", 3), ("C", 2)])
    rho = states.random_density(s, rng)
    t = rho.matrix.reshape(2, 3, 2, 2, 3, 2)                       # t[a, b, c, a', b', c']
    assert np.allclose(rho.ptrace("B").matrix, np.einsum("abcaec->be", t))                     # sum over a, c
    assert np.allclose(rho.ptrace(("C", "A")).matrix, np.einsum("abcdbf->cafd", t).reshape(4, 4))  # sum over b, order (C, A)
    assert np.isclose(rho.ptrace("A").trace(), 1.0)
    a, b = states.random_density(Space.qubits("A"), rng), states.random_density(Space([("B", 3)]), rng)
    assert np.allclose(a.tensor(b).ptrace("A").matrix, a.matrix) and np.allclose(a.tensor(b).ptrace("B").matrix, b.matrix)
    from holo_quant.quantum.linalg import partial_trace as v1_ptrace
    pair = states.random_density(Space.qubits("A", "B"), rng)
    assert np.allclose(pair.ptrace("A").matrix, v1_ptrace(pair.matrix, 0))
    assert np.allclose(pair.ptrace("B").matrix, v1_ptrace(pair.matrix, 1))


def test_partial_transpose_and_permutation():
    rho = states.bell()
    pt = rho.partial_transpose("A")
    assert np.isclose(np.linalg.eigvalsh(pt).min(), -0.5)                            # Peres: Bell is NPT
    rng = _rng(3)
    s = Space([("A", 2), ("B", 3)])
    r = states.random_density(s, rng)
    p = r.permute(("B", "A"))
    assert p.space.names == ("B", "A") and np.allclose(p.ptrace("A").matrix, r.ptrace("A").matrix)


# ------------------------------------------------------------------ physical states
def test_states_are_normalised_hermitian_and_positive():
    rng = _rng(4)
    lib = [states.bell(k) for k in ("phi_plus", "phi_minus", "psi_plus", "psi_minus")]
    lib += [states.werner(v) for v in (0.0, 0.3, 1.0)] + [states.partially_entangled(a) for a in (0.0, 0.4, 1.2)]
    lib += [states.ghz(("A", "B", "C")), states.fock("M", 3, 2), states.bloch((0.3, -0.2, 0.5)),
            states.random_density(Space([("A", 3), ("B", 2)]), rng, rank=2)]
    for r in lib:
        p = r.physicality()
        assert p["hermiticity_error"] < 1e-12 and p["trace_error"] < 1e-12 and p["min_eigenvalue"] > -1e-12
    with pytest.raises(la.PhysicalityError):
        DensityMatrix(np.array([[1.0, 0.2], [0.0, 0.0]]), Space.qubits("A"))       # not Hermitian
    with pytest.raises(la.PhysicalityError):
        DensityMatrix(np.diag([0.7, 0.7]), Space.qubits("A"))                      # trace 1.4
    with pytest.raises(la.PhysicalityError):
        DensityMatrix(np.diag([1.2, -0.2]), Space.qubits("A"))                     # negative
    with pytest.raises(la.PhysicalityError):
        StateVector(np.array([1.0, 1.0]), Space.qubits("A"))                       # not normalised
    v = states.random_pure(Space.qubits("A", "B"), rng)
    assert np.isclose(np.vdot(v.vector, v.vector).real, 1.0)
    assert np.isclose(v.expectation(np.kron(Z, Z), ("A", "B")), v.to_density().expectation(np.kron(Z, Z), ("A", "B")))


# ------------------------------------------------------------------ channels
def _library():
    rng = _rng(5)
    return [ch.identity(), ch.depolarizing(0.3), ch.depolarizing(0.2, d=3), ch.dephasing(0.4),
            ch.amplitude_damping(0.6), ch.generalized_amplitude_damping(0.3, 0.8), ch.pauli_channel(0.1, 0.2, 0.3),
            ch.bit_flip(0.2), ch.phase_flip(0.3), ch.erasure(0.25), ch.erasure(0.1, d=3),
            ch.thermal_relaxation(0.7, 1.0, 0.9, 0.2), ch.unitary(rotation("y", 0.7)),
            ch.replacement(np.diag([0.3, 0.7]), 2), ch.random_channel(2, 3, rng), ch.random_channel(3, 2, rng),
            ch.measure_and_prepare([np.array([1, 0]), np.array([0, 1])], [np.diag([0, 1.0]), np.eye(2) / 2])]


def test_every_library_channel_is_cptp_by_its_choi_matrix():
    for c in _library():
        j = c.choi()
        assert np.allclose(j, j.conj().T, atol=1e-12)
        assert c.is_completely_positive() and c.is_trace_preserving(), c
        assert np.isclose(np.trace(j).real, c.d_in)


def test_choi_superoperator_kraus_round_trips_and_algebra():
    rng = _rng(6)
    for c in _library():
        r1 = ch.Channel.from_choi(c.choi(), c.d_in, c.d_out)
        r2 = ch.Channel.from_superoperator(c.superoperator(), c.d_in, c.d_out)
        rho = states.random_density(Space([("A", c.d_in)]), rng).matrix
        assert np.allclose(r1.apply(rho), c.apply(rho), atol=1e-10) and np.allclose(r2.apply(rho), c.apply(rho), atol=1e-10)
        assert np.allclose((c.superoperator() @ rho.reshape(-1)).reshape(c.d_out, c.d_out), c.apply(rho), atol=1e-12)
    a, b = ch.amplitude_damping(0.3), ch.depolarizing(0.4)
    rho = states.random_density(Space.qubits("A"), rng).matrix
    assert np.allclose(a.then(b).apply(rho), b.apply(a.apply(rho)))
    pair = states.random_density(Space.qubits("A", "B"), rng)
    assert np.allclose(pair.apply_channel(a.tensor(b), ("A", "B")).matrix,
                       pair.apply_channel(a, "A").apply_channel(b, "B").matrix, atol=1e-12)


def test_non_cp_and_non_tp_maps_are_rejected():
    transpose_choi = swap(2)                                     # Choi of the transpose map: not CP
    with pytest.raises(la.PhysicalityError):
        ch.Channel.from_choi(transpose_choi, 2, 2)
    with pytest.raises(la.PhysicalityError):
        ch.Channel([np.diag([1.0, 0.5])])                        # not trace preserving
    with pytest.raises(la.PhysicalityError):
        ch.Instrument([[np.diag([1.0, 0.0])], [np.diag([0.0, 0.5])]])   # effects do not sum to I


def test_channels_have_their_analytic_action_on_the_bloch_vector():
    rng = _rng(7)
    r = states.bloch((0.3, -0.4, 0.5))
    bv = lambda s: co.bloch_vector(s, "A")                                           # noqa: E731
    assert np.allclose(bv(r.apply_channel(ch.depolarizing(0.3), "A")), 0.7 * np.array([0.3, -0.4, 0.5]))
    assert np.allclose(bv(r.apply_channel(ch.dephasing(0.4), "A")), [0.18, -0.24, 0.5])
    g = 0.35
    rd = r.apply_channel(ch.amplitude_damping(g), "A")
    assert np.isclose(rd.matrix[1, 1].real, (1 - g) * r.matrix[1, 1].real)                       # |1> decays to |0>
    assert np.isclose(abs(rd.matrix[0, 1]), np.sqrt(1 - g) * abs(r.matrix[0, 1]))
    gad = ch.generalized_amplitude_damping(1.0, 0.8)                                 # full relaxation
    assert np.allclose(gad.apply(states.random_density(Space.qubits("A"), rng).matrix), np.diag([0.8, 0.2]))
    er = states.bell().apply_channel(ch.erasure(0.3), "A")
    assert er.space.dims == (3, 2) and np.isclose(er.ptrace("A").matrix[2, 2].real, 0.3)


# ------------------------------------------------------------------ measurements
def _instruments():
    rng = _rng(8)
    return [ms.pauli_measurement("x"), ms.pauli_measurement((1, 1, 0)), ms.weak("z", 0.3), ms.trine(), ms.sic(),
            ms.projective([np.array([1, 1j]) / np.sqrt(2), np.array([1, -1j]) / np.sqrt(2)]),
            ms.observable(np.diag([1.0, 1.0, -1.0]), "degenerate"), ch.random_instrument(2, rng, 3)]


def test_measurement_probabilities_sum_to_one_and_post_states_are_physical():
    rng = _rng(9)
    for inst in _instruments():
        d = inst.d_in
        rho = states.random_density(Space([("A", d), ("B", 2)]), rng)
        p = inst.probabilities(rho, "A")
        assert np.isclose(p.sum(), 1.0, atol=1e-12) and (p >= -1e-15).all()
        for k in range(inst.n_outcomes):
            if p[k] > 1e-9:
                post = inst.update(rho, k, "A")
                pp = post.physicality()
                assert pp["trace_error"] < 1e-10 and pp["min_eigenvalue"] > -1e-10
        avg = sum(inst.branch_state(rho, k, "A").matrix for k in range(inst.n_outcomes))
        assert np.allclose(avg, rho.apply_channel(inst.channel(), "A").matrix, atol=1e-12)


def test_known_measurement_values():
    r = states.bloch((0.2, 0.0, 0.6))
    assert np.allclose(ms.pauli_measurement("z").probabilities(r), [0.8, 0.2])
    assert np.allclose(ms.weak("z", 0.5).probabilities(r), [0.5 + 0.5 * 0.5 * 0.6, 0.5 - 0.5 * 0.5 * 0.6])
    w1, pz = ms.weak("x", 1.0), ms.pauli_measurement("x")
    assert all(np.allclose(a, b) for a, b in zip(w1.effects(), pz.effects()))         # eta = 1 is projective
    assert np.allclose(ms.sic().probabilities(states.bloch((0, 0, 1))), [0.5, 1 / 6, 1 / 6, 1 / 6])
    assert np.allclose(ms.trine().probabilities(states.bloch((0, 0, 1))), [2 / 3, 1 / 6, 1 / 6])
    assert ms.observable(np.diag([1.0, 1.0, -1.0])).n_outcomes == 2


def test_sampling_is_reproducible_and_matches_born_probabilities():
    rho = states.bloch((0.0, 0.0, 0.4))
    inst = ms.pauli_measurement("z")

    def draws(seed, n=4000):
        g = RngStreams(seed).child("test").get("bob_meas")
        return np.array([ms.sample(rho, inst, "A", g)[0] for _ in range(n)])

    a, b = draws(5199), draws(5199)
    assert np.array_equal(a, b) and not np.array_equal(a, draws(5198))
    p0 = 0.7
    assert abs(np.mean(a == 0) - p0) < 4 * np.sqrt(p0 * (1 - p0) / len(a))         # Monte-Carlo error, 4 sigma
    recs, final = ms.sequential(states.bell(), [(0.0, "Alice", ms.pauli_measurement("z"), "A"),
                                               (1.0, "Bob", ms.pauli_measurement("z"), "B")],
                                RngStreams(5199).child("seq").get("bob_meas"))
    assert recs[0].time == 0.0 and recs[0].outcome == recs[1].outcome                 # perfect Z-Z correlation of Phi+


# ------------------------------------------------------------------ correlations (analytic control values)
def test_chsh_entanglement_and_information_measures_on_known_states():
    bell = states.bell()
    assert np.isclose(co.chsh_max(bell), 2 * np.sqrt(2))                                 # Tsirelson
    a0, a1 = (0, 0, 1), (1, 0, 0)
    b0, b1 = np.array([1, 0, 1]) / np.sqrt(2), np.array([-1, 0, 1]) / np.sqrt(2)
    assert np.isclose(co.chsh_value(bell, a0, a1, b0, b1), 2 * np.sqrt(2))             # explicit optimal settings
    for v in (0.2, 0.5, 0.9):
        w = states.werner(v)
        assert np.isclose(co.chsh_max(w), 2 * np.sqrt(2) * v)
        assert np.isclose(co.concurrence(w), max(0.0, (3 * v - 1) / 2))                  # Werner: entangled iff v > 1/3
    prod_state = states.product(states.bloch((0, 0, 1), "A"), states.bloch((1, 0, 0), "B"))
    assert co.chsh_max(prod_state) <= 2 + 1e-12 and co.concurrence(prod_state) == 0.0
    for a in (0.1, 0.5, 0.9):
        pe = states.partially_entangled(a)
        c2 = np.cos(a) ** 2
        h = -c2 * np.log2(c2) - (1 - c2) * np.log2(1 - c2)
        assert np.isclose(co.concurrence(pe), abs(np.sin(2 * a)))                        # Wootters
        assert np.isclose(co.entropy(pe.ptrace("B")), h)                                 # entanglement entropy
        assert np.isclose(co.mutual_information(pe, "A", "B"), 2 * h)
        assert np.isclose(co.negativity(pe, "A"), abs(np.sin(2 * a)) / 2)
    assert np.isclose(co.mutual_information(bell, "A", "B"), 2.0) and np.isclose(co.conditional_entropy(bell, "A", "B"), -1.0)
    assert np.isclose(co.log_negativity(bell, "A"), 1.0)


def test_classical_statistics_and_distances():
    bell = states.bell()
    p = co.joint_distribution(bell, ms.pauli_measurement("z"), "A", ms.pauli_measurement("z"), "B")
    assert np.allclose(p, [[0.5, 0], [0, 0.5]]) and np.isclose(co.classical_mutual_information(p), 1.0)
    assert np.isclose(co.covariance(p, [1, -1], [1, -1]), 1.0)
    px = co.joint_distribution(bell, ms.pauli_measurement("z"), "A", ms.pauli_measurement("x"), "B")
    assert np.allclose(px, 0.25) and np.isclose(co.classical_mutual_information(px), 0.0)
    r, s = states.bloch((0, 0, 1)), states.bloch((0, 0, -1))
    assert np.isclose(co.trace_distance(r, s), 1.0) and np.isclose(co.distinguishability(r, s), 1.0)
    assert np.isclose(co.fidelity(r, states.bloch((1, 0, 0))), 0.5)


# ------------------------------------------------------------------ local statistics under remote operations
def test_bobs_reduced_state_under_any_local_operation_of_alice():
    """Computed, not imposed: every non-selective CPTP map / instrument on A leaves rho_B unchanged;
    selective branches change Bob's CONDITIONAL state, their average is rho_B; operations on B or
    global unitaries do change rho_B (the comparison is not blind)."""
    rng = _rng(10)
    for _ in range(20):
        rho = states.random_density(Space([("A", 2), ("B", 2)]), rng)
        rb = rho.ptrace("B").matrix
        c = ch.random_channel(2, 3, rng)
        assert np.allclose(rho.apply_channel(c, "A").ptrace("B").matrix, rb, atol=1e-12)
        inst = ch.random_instrument(2, rng, 3)
        branches = [inst.branch_state(rho, k, "A").ptrace("B").matrix for k in range(3)]
        assert np.allclose(sum(branches), rb, atol=1e-12)
        assert max(co.trace_distance(b / np.trace(b).real, rb) for b in branches) > 1e-3
    rho = states.bell()
    rb = rho.ptrace("B").matrix
    assert co.trace_distance(rho.apply_channel(ch.amplitude_damping(0.5), "B").ptrace("B"), rb) > 0.2
    cnot = np.eye(4)[[0, 1, 3, 2]]
    assert co.trace_distance(states.product(states.bloch((1, 0, 0), "A"), states.bloch((0, 0, 1), "B"))
                             .apply_unitary(cnot, ("A", "B")).ptrace("B"), states.bloch((0, 0, 1), "B")) > 0.4


# ------------------------------------------------------------------ compatibility with v1 and independence
def test_joint_table_of_v1_is_reproduced():
    from holo_quant.qhkc.model import joint_table
    from holo_quant.qhkc.operations import bob_measurements, chip_instruments, source_state
    for family in ("projective", "weak", "amplitude_damping", "rotation"):
        rho0 = source_state("partial", 0.3)
        alice = chip_instruments(family)
        bob = bob_measurements(("X", "Y", "Z"))
        ref = joint_table(rho0, alice, bob)
        rho = DensityMatrix(rho0, Space.qubits("A", "B"))
        for j, a in enumerate(alice):
            inst_a = ch.Instrument([ch.Channel(ks, check=False, trace_preserving=False) for ks in a.outcomes])
            for beta, b in enumerate(bob):
                inst_b = ch.Instrument([ch.Channel(ks, check=False, trace_preserving=False) for ks in b.outcomes])
                for k in range(inst_a.n_outcomes):
                    branch = inst_a.branch_state(rho, k, "A")
                    pb = inst_b.probabilities(branch, "B")
                    assert np.allclose(pb, ref[j, beta, k], atol=1e-12)


def test_qhkc_sim_is_independent_of_v1():
    """v2 imports neither the v1 quantum core nor the v1 QHKC model (independent implementation, so
    agreement between the two is a genuine cross-check); nothing in it reads files via open / eval /
    exec. The one exception is ``bridge.py``, the adapter that hands v2 records to the v1 decoders;
    the physics (every module outside ``bridge.py`` and ``studies/``) imports neither the bridge nor
    the studies."""
    pkg = ROOT / "src" / "holo_quant" / "qhkc_sim"
    for f in pkg.rglob("*.py"):
        rel = f.relative_to(pkg).as_posix()
        tree = ast.parse(f.read_text(encoding="utf-8"))
        physics = rel != "bridge.py" and not rel.startswith("studies/")
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level >= 2 and rel != "bridge.py":
                mod = node.module or ""
                if node.level == 2 and rel.count("/") == 1 and mod.split(".")[0] in ("bridge", "studies"):
                    assert not physics, f            # a subpackage importing the bridge / studies
                    continue
                assert mod not in ("quantum", "qhkc") and not mod.startswith(("quantum.", "qhkc.")), f
            if isinstance(node, ast.ImportFrom) and physics:
                mod = node.module or ""
                assert not (node.level == 1 and mod.split(".")[0] in ("bridge", "studies")), f
            if isinstance(node, ast.Name):
                assert node.id not in ("open", "eval", "exec"), f
