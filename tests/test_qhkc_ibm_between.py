"""Agreement of two second particles: artificial records only."""
import numpy as np

from holo_quant.qhkc_ibm import between
from holo_quant.qhkc_ibm.plan import ARMS, PER_JOB

RUNS = 400


def made(seed, pairs=5, jobs=12, controlled=0.0, coupled=0.0, runs=RUNS, only="silent"):
    """Correlation of every two B: ``coupled`` always, ``controlled`` x (sign of A1) x (sign of A2) in the arm ``only``."""
    rng, cells = np.random.default_rng(seed), np.array([(ARMS.index(a), i) for a, n in PER_JOB.items() for i in range(4) for _ in range(n // 4)])
    order = np.stack([np.stack([rng.permutation(cells) for _ in range(pairs)], 1) for _ in range(jobs)])
    common = rng.normal(size=(jobs, len(cells), 1, runs))
    s = np.where(order[..., 0] == ARMS.index(only), 1.0 - 2 * (order[..., 1] % 2), 0)[..., None]
    x = rng.normal(size=(jobs, len(cells), pairs, runs)) + np.sqrt(controlled) * s * common + np.sqrt(coupled) * rng.normal(size=common.shape)
    return np.array([between.correlations((q > 0).astype(np.uint8)) for q in x]), order


def test_controlled_agreement_is_found_and_told_from_a_constant_one():
    r = between.search(*made(1, controlled=0.02), RUNS)
    assert r["controlled"]["p"] < 1e-6
    r = between.search(*made(2, coupled=0.02), RUNS)
    assert r["coupled"]["p"] < 1e-6 and r["controlled"]["p"] > 0.01


def test_controls_stay_silent():
    d = made(3, controlled=0.02)
    assert between.search(*d, RUNS, "product")["controlled"]["p"] > 0.01 and between.search(*d, RUNS, sham=True)["controlled"]["p"] > 0.01


def test_false_alarms():
    r = [between.search(*made(100 + k, jobs=6, runs=150), 150) for k in range(60)]
    for name in ("coupled", "controlled"):
        p = np.array([q[name]["p"] for q in r])
        assert (p < 0.01).sum() <= 3 and 0.3 < np.mean([q[name]["p_each"] for q in r]) < 0.7
