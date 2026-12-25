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
