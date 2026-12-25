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
