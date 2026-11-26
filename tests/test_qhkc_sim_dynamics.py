"""QHKC-sim v2, stage S2: Hamiltonian and GKSL dynamics, environments with memory, pulses and
protocols, scenario executor, process tensor. Every model is checked against a known analytic
solution; locality results (Bob's reduced state under Alice's actions) are computed, never imposed,
and the physical-channel controls show the checks are not blind."""
import numpy as np
import pytest

from holo_quant.qhkc_sim import channels as ch
from holo_quant.qhkc_sim import correlations as co
from holo_quant.qhkc_sim import environment as env
from holo_quant.qhkc_sim import evolution as ev
from holo_quant.qhkc_sim import interaction as it
from holo_quant.qhkc_sim import measurement as ms
from holo_quant.qhkc_sim import process_tensor as pt
from holo_quant.qhkc_sim import states
from holo_quant.qhkc_sim.dynamics import Hamiltonian, Lindbladian, blp, unitary_propagator
from holo_quant.qhkc_sim.operators import SIGMA_MINUS, X, Y, Z, rotation
from holo_quant.qhkc_sim.space import Space
from holo_quant.qhkc_sim.state import DensityMatrix

QA = Space.qubits("A")
GROUND = states.basis_state(QA, (0,))
EXCITED = states.basis_state(QA, (1,))


def _rng(k=0):
    return np.random.default_rng(31000 + k)


def _random_lindbladian(rng, space):
    d = space.dim
    h = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    h = h + h.conj().T
    ls = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(3)]
    return Lindbladian(Hamiltonian(space, [(1.0, h, space.names)]), [(0.3 * (i + 1), l, space.names) for i, l in enumerate(ls)])


# ------------------------------------------------------------------ GKSL generator: structural properties
def test_generator_is_trace_and_hermiticity_preserving_and_propagators_are_cptp():
    rng = _rng(1)
    sp = Space([("A", 2), ("B", 3)])
    lind = _random_lindbladian(rng, sp)
    g = lind.generator()
    tr = np.eye(sp.dim).reshape(-1)                                     # row-major vec(I): trace functional
    assert np.max(np.abs(tr @ g)) < 1e-12
    p = lind.propagator(0.0, 0.7)
    c = ch.Channel.from_superoperator(p, sp.dim, sp.dim)              # raises unless completely positive
    assert c.is_trace_preserving(1e-9)
    rho = states.random_density(sp, rng)
    out = lind.evolve(rho, [0, 0.3, 0.7])[-1]
    phys = out.physicality()
    assert phys["hermiticity_error"] < 1e-12 and phys["trace_error"] < 1e-12 and phys["min_eigenvalue"] > -1e-12
    with pytest.raises(ValueError):
        Lindbladian(Hamiltonian(QA), [(-0.1, Z, "A")])
    with pytest.raises(ValueError):
        Hamiltonian(QA, [(1.0, SIGMA_MINUS, "A")])                   # not Hermitian


# ------------------------------------------------------------------ analytic solutions
def test_rabi_oscillation_with_and_without_detuning():
    for omega, delta in ((2.0, 0.0), (1.5, 2.0)):
        lind = Lindbladian(Hamiltonian(QA, [(omega / 2, X, "A"), (delta / 2, Z, "A")]))
        ts = np.linspace(0, 4, 9)
        w = np.hypot(omega, delta)
        p1 = [s.matrix[1, 1].real for s in lind.evolve(GROUND, ts)]
        assert np.allclose(p1, (omega / w) ** 2 * np.sin(w * ts / 2) ** 2, atol=1e-12)


def test_t1_t2_and_thermal_steady_state():
    t1, t2, n = 2.0, 1.5, 0.2
    lind = Lindbladian(Hamiltonian(QA), env.thermal_relaxation("A", t1, t2, n))
    ts = np.linspace(0, 5, 11)
    g = (2 * n + 1) / t1
    pe = [s.matrix[1, 1].real for s in lind.evolve(EXCITED, ts)]
    assert np.allclose(pe, n / (2 * n + 1) + (1 - n / (2 * n + 1)) * np.exp(-g * ts), atol=1e-12)
    plus = DensityMatrix.pure(np.array([1, 1]) / np.sqrt(2), QA)
    coh = [2 * abs(s.matrix[0, 1]) for s in lind.evolve(plus, ts)]
    assert np.allclose(coh, np.exp(-ts / t2), atol=1e-12)
    late = lind.evolve(plus, [0, 60.0])[-1]
    assert np.isclose(late.matrix[1, 1].real, n / (2 * n + 1), atol=1e-10)
    with pytest.raises(ValueError):
        env.thermal_relaxation("A", 1.0, 2.5)                          # T2 > 2 T1 is unphysical


def test_finite_time_relaxation_channel_equals_the_master_equation():
    for t1, t2, n, t in ((1.0, 0.8, 0.0, 0.5), (2.0, 1.2, 0.3, 1.7)):
        lind = Lindbladian(Hamiltonian(QA), env.thermal_relaxation("A", t1, t2, n))
        assert np.allclose(lind.propagator(0, t), ch.thermal_relaxation(t, t1, t2, n).superoperator(), atol=1e-12)


def test_damped_jaynes_cummings_pseudomode_and_blp_memory():
    """Exact pseudomode vs the analytic G(t) (Breuer & Petruccione 10.1) in the weak (Markov-like)
    and strong (memory) regimes; BLP information back-flow only in the strong regime."""
    ts = np.linspace(0, 8, 161)
    for gamma0, lam, memory in ((0.2, 1.0, False), (5.0, 1.0, True)):
        pm = env.pseudomode("A", "M", gamma0, lam)
        traj = {}
        for name, s in (("e", EXCITED), ("g", GROUND)):
            sc = ev.Scenario(s.tensor(pm.vacuum()), environments=[pm])
            traj[name] = ev.run(sc, ts).reduced("A")
        g = env.damped_jc_amplitude(ts, gamma0, lam)
        assert np.allclose([r.matrix[1, 1].real for r in traj["e"]], np.abs(g) ** 2, atol=1e-12)
        dist = [co.trace_distance(a, b) for a, b in zip(traj["e"], traj["g"])]
        assert np.allclose(dist, np.abs(g) ** 2, atol=1e-12)
        assert (blp(dist) > 0.05) if memory else (blp(dist) < 1e-12)


# ------------------------------------------------------------------ pulses: shape, intensity, duration, detuning
@pytest.mark.parametrize("shape", ["square", "cosine", "gaussian"])
def test_pulse_area_theorem(shape):
    pulse = it.Pulse(3.0, 0.2, 1.0, axis=(1, 1, 0), shape=shape)
    h = Hamiltonian(QA, pulse.terms("A"))
    u = unitary_propagator(h, 0.0, 1.5, max_step=1e-3)
    target = rotation((1, 1, 0), pulse.area())
    assert np.max(np.abs(u - target)) < 1e-5


def test_intensity_and_duration_enter_through_the_area_unless_detuned():
    a = it.Pulse(2.0, 0.0, 1.0, "x")
    b = it.Pulse(4.0, 0.0, 0.5, "x")
    ua = unitary_propagator(Hamiltonian(QA, a.terms("A")), 0, 1.2)
    ub = unitary_propagator(Hamiltonian(QA, b.terms("A")), 0, 1.2)
    assert np.allclose(ua, ub, atol=1e-12)
    ad, bd = it.Pulse(2.0, 0.0, 1.0, "x", detuning=1.5), it.Pulse(4.0, 0.0, 0.5, "x", detuning=1.5)
    uad = unitary_propagator(Hamiltonian(QA, ad.terms("A")), 0, 1.2)
    ubd = unitary_propagator(Hamiltonian(QA, bd.terms("A")), 0, 1.2)
    assert np.max(np.abs(uad - ubd)) > 0.05
    p1 = abs(uad[1, 0]) ** 2                                         # Rabi formula with detuning
    w = np.hypot(2.0, 1.5)
    assert np.isclose(p1, (2.0 / w) ** 2 * np.sin(w * 1.0 / 2) ** 2, atol=1e-10)


def test_propagation_methods_agree():
    rng = _rng(2)
    pm = env.pseudomode("A", "M", 2.0, 1.0)
    rho = states.random_density(Space.qubits("A", "B"), rng).tensor(pm.vacuum())
    sc = ev.Scenario(rho, dissipators=env.thermal_relaxation("B", 1.5, 1.0), couplings=[it.exchange(0.4, "A", "B", "xy")],
                     environments=[pm])
    lind = sc.lindbladian()
    ts = np.linspace(0, 2, 5)
    a = lind.evolve(rho, ts, method="expm")
    b = lind.evolve(rho, ts, method="ode")
    c = lind.evolve(rho, ts, method="krylov")
    for x, y, z in zip(a, b, c):
        assert np.allclose(x.matrix, y.matrix, atol=1e-8) and np.allclose(x.matrix, z.matrix, atol=1e-10)


# ------------------------------------------------------------------ process tensor
def _pseudomode_process(gamma0, times=(0, 0.4, 0.8, 1.2)):
    pm = env.pseudomode("A", "M", gamma0, 1.0)
    st = states.bloch((0.3, 0.1, 0.5), "A").tensor(pm.vacuum())
    return pt.DilatedProcess.from_lindbladian(st, "A", ev.Scenario(st, environments=[pm]).lindbladian(), list(times))


def _markov_process(times=(0, 0.4, 0.8, 1.2)):
    lind = Lindbladian(Hamiltonian(QA, [(0.7, X, "A")]), env.thermal_relaxation("A", 1.0, 0.9))
    return pt.DilatedProcess.from_lindbladian(states.bloch((0.3, 0.1, 0.5), "A"), "A", lind, list(times))


def test_process_tensor_is_a_valid_causal_comb():
    proc = _pseudomode_process(5.0)
    u = proc.choi()
    p = u.physicality()
    assert p["trace_error"] < 1e-12 and p["min_eigenvalue"] > -1e-12 and p["hermiticity_error"] < 1e-12
    names = list(u.space.names)
    no_out = u.ptrace(names[:-1])                                     # Tr_out Upsilon
    rest = u.ptrace(names[:-2]).tensor(DensityMatrix.maximally_mixed(Space([(names[-2], 2)])))
    assert np.allclose(no_out.matrix, rest.matrix, atol=1e-12)        # causality: the last input is uncorrelated


@pytest.mark.parametrize("maker", [_markov_process, lambda: _pseudomode_process(5.0)])
def test_link_product_predicts_every_intervention_sequence(maker):
    proc = maker()
    u = proc.choi()
    rng = _rng(3)
    for _ in range(4):
        seq = [ch.random_channel(2, 2, rng) for _ in range(proc.k)]
        assert np.allclose(pt.predict(u, seq), proc.output(seq).matrix, atol=1e-12)
        inst = ch.random_instrument(2, rng, 2)
        seq = [inst.branches[0], ch.unitary(rotation("y", 1.1)), inst.branches[1]]    # trace-decreasing branches
        assert np.allclose(pt.predict(u, seq), proc.output(seq).matrix, atol=1e-12)


def test_memory_measure_and_causal_break_separate_markov_from_non_markov():
    early = [ch.identity(), ch.unitary(X), ch.amplitude_damping(1.0)]
    reset = np.diag([1.0, 0.0])
    markov = _markov_process()
    assert pt.memory(markov.choi(), 3) < 1e-10 and pt.causal_break(markov, early, reset) < 1e-12
    decoupled = _pseudomode_process(0.0)                              # environment present, coupling zero
    assert pt.memory(decoupled.choi(), 3) < 1e-10
    strong = _pseudomode_process(5.0)
    assert pt.memory(strong.choi(), 3) > 0.1 and pt.causal_break(strong, early, reset) > 1e-2
    u = strong.choi()
    prod_ = pt.markov_product(u, 3)
    assert co.trace_distance(u, prod_) > 1e-2


# ------------------------------------------------------------------ scenarios, events, histories
def test_events_ordering_and_histories_average_to_the_non_selective_run():
    bell_m = states.bell()
    alice = it.Protocol("Alice", ("A",), pulses=[(it.Pulse(2.0, 0.1, 0.5, "y"), "A")],
                        operations=[(0.5, X, "A", "flip"), (0.8, ms.pauli_measurement("x"), "A", "MX")])
    bob = it.Protocol("Bob", ("B",), operations=[(0.6, ms.weak("z", 0.4), "B", "WZ"), (1.0, ms.pauli_measurement("y"), "B", "MY")])
    sc = ev.Scenario(bell_m, protocols=[alice, bob], dissipators=env.thermal_relaxation("B", 2.0))
    traj = ev.run(sc, [0.0, 0.5, 1.2])
    hist = ev.histories(sc, 1.2)
    assert np.isclose(sum(b.probability for b in hist), 1.0, atol=1e-12) and len(hist) == 8
    avg = sum(b.probability * b.state.matrix for b in hist)
    assert np.allclose(avg, traj.states[-1].matrix, atol=1e-12)
    only_flip = ev.Scenario(states.basis_state(Space.qubits("A", "B"), (0, 0)),
                            protocols=[it.Protocol("Alice", ("A",), operations=[(0.5, X, "A", "flip")])])
    s = ev.run(only_flip, [0.0, 0.5]).states
    assert np.isclose(s[0].ptrace("A").matrix[1, 1].real, 0.0) and np.isclose(s[1].ptrace("A").matrix[1, 1].real, 1.0)


def test_sequential_law_reproduces_v1_exact_enumeration():
    from holo_quant.qhkc.exact import marginal, sequence_law
    from holo_quant.qhkc.operations import bob_measurements, chip_instruments, source_state
    for family in ("projective", "weak", "rotation"):
        rho0 = source_state("partial", 0.4)
        inst = chip_instruments(family)
        bob = bob_measurements(("X", "Y", "Z"), 0.5)
        a_idx, b_idx = [1, 2, 1, 0], [2, 0, 1, 2]
        probs, _, b_lab = sequence_law(rho0, [inst[i] for i in a_idx], [bob[i] for i in b_idx], order="alice_first", refresh=0)
        ref = marginal(probs, b_lab)
        conv = lambda v1: ch.Instrument([ch.Channel(ks, check=False, trace_preserving=False) for ks in v1.outcomes])  # noqa: E731
        alice = it.Protocol("Alice", ("A",), operations=[(float(t), conv(inst[i]), "A", f"a{t}") for t, i in enumerate(a_idx)])
        bobp = it.Protocol("Bob", ("B",), operations=[(t + 0.5, conv(bob[i]), "B", f"b{t}") for t, i in enumerate(b_idx)])
        sc = ev.Scenario(DensityMatrix(rho0, Space.qubits("A", "B")), protocols=[alice, bobp])
        law = ev.outcome_law(ev.histories(sc, 4.0), "Bob")
        assert set(law) == set(ref) and max(abs(law[k] - ref[k]) for k in ref) < 1e-12


# ------------------------------------------------------------------ Alice -> Bob: locality is computed
def _alice(kind, rng):
    if kind == "idle":
        return it.Protocol("Alice", ("A",))
    if kind == "pi_x":
        return it.Protocol("Alice", ("A",), pulses=[(it.Pulse(np.pi / 0.4, 0.2, 0.4, "x"), "A")])
    if kind == "gauss_detuned":
        return it.Protocol("Alice", ("A",), pulses=[(it.Pulse(6.0, 0.1, 0.9, "y", "gaussian", 2.0), "A")])
    if kind == "measure":
        return it.Protocol("Alice", ("A",), operations=[(0.5, ms.pauli_measurement("z"), "A", "MZ")])
    return it.Protocol("Alice", ("A",), operations=[(0.3, ch.random_channel(2, 2, rng), "A", "rc"),
                                                     (0.7, ch.random_instrument(2, rng, 3), "A", "ri")])


KINDS = ("idle", "pi_x", "gauss_detuned", "measure", "random")
TIMES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]


def _bob_spread(sc, rng):
    ref = ev.run(sc, TIMES).reduced("B")
    return max(co.trace_distance(a, b) for k in KINDS for a, b in zip(ev.run(sc.with_protocol(_alice(k, rng)), TIMES).reduced("B"), ref))


def test_locality_violations_are_rejected_at_protocol_level():
    with pytest.raises(it.LocalityError):
        ev.Scenario(states.bell(), protocols=[it.Protocol("Alice", ("A",), pulses=[(it.Pulse(1.0, 0.0, 1.0), "B")])])
    with pytest.raises(it.LocalityError):
        ev.Scenario(states.bell(), protocols=[it.Protocol("Alice", ("A",), operations=[(0.1, np.kron(X, X), ("A", "B"), "xx")])])


def test_bobs_state_and_outcome_law_do_not_depend_on_alice_with_separate_environments():
    rng = _rng(4)
    pm = env.pseudomode("A", "MA", 4.0, 1.0)
    sc = ev.Scenario(states.bell().tensor(pm.vacuum()), protocols=[_alice("idle", rng)],
                     dissipators=env.thermal_relaxation("B", 3.0, 2.0, 0.1), environments=[pm])
    assert sc.nonlocal_elements() == []
    assert _bob_spread(sc, rng) < 1e-12
    joint_ref = ev.run(sc, TIMES).reduced(("A", "B"))
    joint = ev.run(sc.with_protocol(_alice("pi_x", rng)), TIMES).reduced(("A", "B"))
    assert max(co.trace_distance(a, b) for a, b in zip(joint, joint_ref)) > 0.3         # the joint state does change
    bob = it.Protocol("Bob", ("B",), operations=[(0.6, ms.weak("x", 0.5), "B", "W"), (1.1, ms.pauli_measurement("z"), "B", "Z")])
    laws = [ev.outcome_law(ev.histories(sc.with_protocol(bob).with_protocol(_alice(k, rng)), 1.2), "Bob") for k in KINDS]
    assert max(abs(law[key] - laws[0][key]) for law in laws for key in laws[0]) < 1e-12


@pytest.mark.parametrize("control", ["exchange_zz", "exchange_xy", "shared_mode"])
def test_physical_channels_between_parties_are_seen_and_flagged(control):
    """Couplings and a shared environment DO carry Alice's action to Bob -- with or without
    entanglement -- and the scenario reports them as non-local elements."""
    rng = _rng(5)
    product_state = states.product(states.bloch((0, 0, 1), "A"), states.bloch((1, 0, 0), "B"))
    for init in (states.bell(), product_state):
        if control == "shared_mode":
            sh = env.shared_mode("S", ("A", "B"), 1.0, 0.5)
            sc = ev.Scenario(init.tensor(sh.vacuum()), protocols=[_alice("idle", rng)], environments=[sh])
        else:
            sc = ev.Scenario(init, protocols=[_alice("idle", rng)], couplings=[it.exchange(0.8, "A", "B", control[-2:])])
        assert sc.nonlocal_elements()
        assert _bob_spread(sc, rng) > 1e-2


def test_mode_truncation_error_is_controlled():
    """Finite dimension: with both qubits excited and one shared lossless mode, at most 2 photons
    exist (the excitation number is conserved), so n_max = 2 is exact (= n_max = 4) while n_max = 1
    truncates measurably. Single-excitation pseudomodes are exact at n_max = 1 (tested above)."""
    ts = np.linspace(0, 3, 13)
    pops = {}
    for n_max in (1, 2, 4):
        sh = env.shared_mode("S", ("A", "B"), 1.0, 0.0, n_max=n_max)
        sc = ev.Scenario(states.basis_state(Space.qubits("A", "B"), (1, 1)).tensor(sh.vacuum()), environments=[sh])
        pops[n_max] = np.array([s.matrix[1, 1].real for s in ev.run(sc, ts).reduced("B")])
    assert np.max(np.abs(pops[2] - pops[4])) < 1e-12
    assert np.max(np.abs(pops[1] - pops[4])) > 1e-2


def test_runs_are_bitwise_reproducible():
    rng = _rng(6)
    sc = ev.Scenario(states.bell(), protocols=[_alice("gauss_detuned", rng)], dissipators=env.thermal_relaxation("B", 2.0, 1.0))
    a = ev.run(sc, TIMES).states
    b = ev.run(sc, TIMES).states
    assert all(np.array_equal(x.matrix, y.matrix) for x, y in zip(a, b))
