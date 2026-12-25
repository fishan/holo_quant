"""Stage C of the v3 validation: reduced runs of the studies and tests that the checks can fail."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def config(name):
    return json.loads((ROOT / "configs" / f"qhkc_sim_v3_{name}.json").read_text(encoding="utf-8"))


def test_c1_reduced_run():
    from holo_quant.qhkc_v3 import stage_c12 as c

    rng = np.random.default_rng(5389)
    assert max(c.math_states(rng, 4).values()) < 1e-12
    ch = c.math_channels(rng, 16)
    assert ch.pop("invalid maps rejected (of 4)") == 4 and max(ch.values()) < 1e-12
    meas, steering = c.math_measurements(rng, 4)
    assert max(meas.values()) < 1e-12 and min(steering) > 0.1


def test_c2_series_is_silent_and_controls_are_not():
    from holo_quant.qhkc_v3 import stage_c12 as c

    cfg = config("stage_c12")
    cfg["series"].update(tests_per_seed=20, highprec_per_seed=2)
    cfg["controls"].update(n=3, strengths=[1e-8, 1e-2])
    out = c.series((5388, cfg["series"]))
    assert all(r["d_bob"] <= r["bound"] for r in out["rows"])
    assert max(r["highprec"] for r in out["rows"] if r["highprec"] is not None) < 1e-40
    assert max(r["d_joint"] for r in out["rows"]) > 0.1
    for kind in ("coupling", "shared_mode", "classical", "artificial"):
        assert all(r["d_bob"] > r["bound"] for r in c.control((kind, 5387, cfg["controls"], 5)))


def test_c2_records_reproduce_the_reported_distance():
    from holo_quant.qhkc_v3 import stage_c12 as c

    cfg = config("stage_c12")
    cfg["series"].update(tests_per_seed=5, highprec_per_seed=0)
    out = c.series((5386, cfg["series"]))
    for r in out["rows"]:
        rec = lambda q: out["records"][f"5386/{r['index']}/{q}"]                    # noqa: E731, B023
        dims = [d for _, d in r["space"]]
        d = abs(np.linalg.eigvalsh(rec("rho_after") - rec("rho_reference"))).sum() / 2
        assert abs(d - r["d_joint"]) < 1e-14 and rec("rho_after").shape[0] == np.prod(dims)


def test_c3_signal_follows_the_interaction_graph():
    from holo_quant.qhkc_v3 import stage_c3 as c

    cfg = config("stage_c3")
    mc = {**cfg["models"], "n_t": 5, "alpha": 0.6}
    for name in ("independent Markov baths", "private spin bath of Bob (3)", "collective pure dephasing",
                 "collective decay", "exchange coupling", "chain through 2 modes"):
        m = c.model((mc, name))
        assert m["joint_flip"] > 0.1 and m["physicality"] > -1e-9
        assert (m["bob_flip"] > 1e-3) if m["expected_signal"] else (m["bob_flip"] < 1e-9), name
    assert all(abs(x["slope"] - x["expected"]) < 0.05 for x in c.chain(cfg["chain"]))


def test_c3_exact_references():
    from holo_quant.qhkc_v3 import stage_c3 as c

    cfg = config("stage_c3")
    d = c.dephasing(({**cfg["dephasing"], "modes": 20, "n_t": 6}, 3.0, 0.0))
    assert d["err_modes"] < 1e-10
    k = c.kernel(({**cfg["kernel"], "n_t": 41}, 5.0))
    assert k["err_population"] < 1e-4 and k["blp"] > 0.1 and k["steps_agree"] == k["steps_used"]
    s = c.spin_bath(({**cfg["spin_bath"], "n_t": 11}, 3))
    assert s["err_ising"] < 1e-10 and s["max_d_bob"] < 1e-10 and s["min_d_joint"] > 0.1


def test_c4_certificate_and_its_failure_with_a_link():
    from holo_quant.qhkc_v3 import stage_c4 as c

    cfg = {**config("stage_c4"), "seeds": {"strategies": 5383, "sequences": 5383}}
    ref = c.cert_job((cfg, "idle", False))
    for name in ("random instrument 2", "monitoring", "measure and reset"):
        x = c.cert_job((cfg, name, False))
        assert x["residual"] < 1e-12 and np.abs(x["lam"] - ref["lam"]).max() < 1e-12
    s = c.scenario(cfg, None, 1e-6)
    assert 1e-8 < c.certificate(c.segment_superoperator(s, 0.0, 0.6), 2, 6)[1] < 1e-5


def test_c4_contraction_parity_and_truncation():
    from holo_quant.qhkc_v3 import stage_c4 as c

    cfg = {**config("stage_c4"), "seeds": {"strategies": 5382, "sequences": 5382}}
    p = c.process_job((cfg, 2, 0.0))
    assert p["vs_swap_construction"] < 1e-12 and p["mixed"]["trace_distance"] < 1e-10
    base, maps = c.segment_maps(cfg, ["flip", "pulse"])
    whole = c.comb(base.initial.matrix, maps, list(base.space.dims), 1)
    parts = [c.comb(base.initial.matrix, maps, list(base.space.dims), 1, f) for f in range(16)]
    assert np.allclose(np.concatenate(parts).ravel(), whole.ravel(), atol=1e-15)
    par = c.parity_control(3)["by_number_of_times"]
    assert max(par[1], par[2]) < 1e-12 and abs(par[3] - 1) < 1e-12
    m = c.memory_job((cfg, 2))["distance_to_exact"]
    assert m[2] < 1e-12 < 1e-3 < m[1]


def test_c5_numerics_reduced():
    from holo_quant.qhkc_v3 import stage_c5 as c

    cfg = config("stage_c5")
    s = c.step_convergence({"steps": [0.05, 0.025, 0.0125]})
    assert all(abs(v["orders"][-1] - 2) < 0.05 for v in s.values())
    o = c.ordering()
    assert max(o["parties_swapped"], o["list_order_vs_explicit"]) < 1e-14 < 1e-2 < o["other_order"]
    f = c.false_signal({**cfg, "false_signal": {"rtols": [1e-3], "steps": [0.2]}})
    assert f["expm"]["0.2"]["rho_B"] < 1e-13                       # exponential propagators create no signal ...
    assert 1e-7 < f["ode"]["0.001"]["rho_B"] < 0.1                 # ... a loose adaptive solver does
    assert c.representations((cfg, 4))["difference"] < 1e-12


def test_exp_circuit_law_against_qutip():
    """The vectorised circuit law of the tomography models against an explicit QuTiP calculation."""
    import qutip as qt

    from holo_quant.qhkc_v3 import stage_c_exp as s

    rng = np.random.default_rng(5392)
    h = (lambda m: 0.05 * (m + m.conj().T))(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    v = np.r_[0.03, 0.05, 0.04, 0.02, 0.4, 1.1, 0.3]
    t = (21.0, 30.0)
    maps, mem0, gap = s._qubit_memory(h, v, t)
    spam = (0.03, 0.05, 0.1, 0.02, 0.07, 0.12, 0.04)
    law = s.circuit_law(maps, mem0, spam, gap)
    assert abs(law.sum((-1, -2)) - 1).max() < 1e-12
    dims = [[2, 2], [2, 2]]
    q = lambda m: qt.Qobj(m, dims=dims)                                             # noqa: E731
    sm = np.array([[0, 1], [0, 0]])
    r = v[:4] ** 2
    ls = [np.sqrt(r[0]) * q(np.kron(sm, np.eye(2))), np.sqrt(r[1] / 2) * q(np.kron(np.diag([1, -1]), np.eye(2))),
          np.sqrt(r[2]) * q(np.kron(np.eye(2), sm)), np.sqrt(r[3] / 2) * q(np.kron(np.eye(2), np.diag([1, -1])))]
    liou = qt.liouvillian(q(h), ls)
    g = np.sin(v[6]) ** 2
    kr = [np.kron(np.eye(2), np.diag([1, np.sqrt(1 - g) * np.exp(1j * v[5])])), np.kron(np.eye(2), np.sqrt(g) * sm)]
    p0, b10, b01, c10, c01, dec, exc = spam
    rb, rc = [[1 - b10, b01], [b10, 1 - b01]], [[1 - c10, c01], [c10, 1 - c01]]
    pro = s._RHO
    for i, j, k, l in ((0, 1, 3, 2), (4, 0, 5, 1), (3, 2, 2, 0)):
        rho = q(np.kron((1 - p0) * pro[i] + p0 * pro[i ^ 1], mem0))
        rho = qt.vector_to_operator((liou * t[0]).expm() * qt.operator_to_vector(rho)).full()
        exact = np.zeros((2, 2))
        for x in (0, 1):
            m = np.einsum("ab,bmcn,ca->mn", pro[2 * j + x], rho.reshape(2, 2, 2, 2), np.eye(2))
            prep = (1 - exc) * pro[k] + exc * pro[k ^ 1] if x == 0 else (1 - dec) * pro[k ^ 1] + dec * pro[k]
            full = np.kron(prep, m)
            full = sum(a @ full @ a.conj().T for a in kr)
            end = qt.vector_to_operator((liou * t[1]).expm() * qt.operator_to_vector(q(full))).full()
            for y in (0, 1):
                w = np.trace(np.kron(pro[2 * l + y], np.eye(2)) @ end).real
                exact += w * np.outer([rb[0][x], rb[1][x]], [rc[0][y], rc[1][y]])
        assert np.allclose(law[i, j, k, l], exact, atol=1e-10)


def test_exp_process_matrix_and_labels():
    from holo_quant.qhkc_v3 import exp_data, stage_c_exp as s

    rng = np.random.default_rng(5393)
    n = rng.integers(0, 100, (6, 3, 6, 3, 2, 2))
    assert (exp_data.relabel(exp_data.relabel(n)) == n).all()
    ident = np.eye(4, dtype=complex)
    law = lambda a, b: exp_data.relabel(s.circuit_law((a, b), np.ones((1, 1), complex), np.zeros(7)))      # noqa: E731
    w = s.process_matrix(law(ident, ident))
    m = s.metrics(w)
    assert abs(m["D"]) < 1e-9 and m["negativity"] < 1e-9 and np.abs(s.nearest_process(w) - w).max() < 1e-8
    noisy = w + 0.05 * (lambda a: a + a.conj().T)(rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16)))
    p = s.nearest_process(noisy)
    assert np.linalg.eigvalsh(p)[0] > -1e-8 and abs(np.trace(p) - 4) < 1e-7
    for _ in range(20):                                                                             # variational optimality
        a, b = (s._channel(rng.normal(size=32)) for _ in range(2))
        q = s.process_matrix(law(a, b))
        assert np.vdot(noisy - p, q - p).real < 1e-6


def test_exp_bell_and_phase_qubits_on_synthetic_data():
    from holo_quant.qhkc_v3 import stage_c_exp as s

    cfg = config("stage_c_exp")
    b, u = cfg["bell"], cfg["ucsb"]
    ideal = s.bell_law(s.pair_state(1.0, 1.0, -1), {"A": 1.0, "B": 1.0}, 0.0)
    assert abs(s.chsh(ideal, -1) - 2 * np.sqrt(2)) < 1e-12
    assert abs(s.chsh(s.bell_law(s.pair_state(1.0, 1.0, 1), {"A": 1.0, "B": 1.0}, 0.0), 1) - 2 * np.sqrt(2)) < 1e-12
    p = s.bell_law(s.pair_state(b["fidelity"], 1.0, -1), b["readout"], b["epsilon"])
    rng = np.random.default_rng(5394)
    n = np.array([[rng.multinomial(20000, p[i, j].ravel()).reshape(2, 2) for j in (0, 1)] for i in (0, 1)])
    assert s.g_test(n, p, rng, 500)["p"] > 0.01 and min(t["p"] for t in s.signalling(n)) > 1e-3
    bad = n.copy()
    bad[1, :, :, 0] += 1500                                                                         # a planted signal A -> B
    assert min(t["p"] for t in s.signalling(bad) if t["who"] == "B given a") < 1e-6
    labels = ["II", "XI", "YI", "IX", "XX", "YX", "IY", "XY", "YY"]
    slow = dict(u, S_over_h=1e-9, T1=1e12, T2=1e12, pi_pulse=1e-3, tomography_pulse=1e-3)
    q = s.ucsb_simulate(slow, labels, (1, -1))
    rho = s.ucsb_reconstruct(q, labels, (1, -1), (u["F0"], u["F1"]))
    assert abs(rho[1, 1] - 1) < 1e-6 and np.abs(rho - np.diag([0, 1, 0, 0])).max() < 1e-6            # only B excited
