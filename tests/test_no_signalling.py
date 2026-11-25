"""No-signalling: exact (density matrices) and statistical (samples), plus validator sensitivity."""
import numpy as np
import pytest

from _helpers import pauli_measurements
from holo_quant.analysis.validation import exact_no_signalling, statistical_no_signalling
from holo_quant.config import NoiseConfig
from holo_quant.experiments.controls import SyntheticLeakSource
from holo_quant.quantum import (
    AliceCondition,
    BellSource,
    CausalEngine,
    LocalEngine,
    MeasurementBasis,
    UnitarySpec,
    build_schedule,
)
from holo_quant.rng import RngStreams

BASES = [MeasurementBasis.preset(b) for b in "XYZ"]
SPEC_CONDITIONS = tuple(
    AliceCondition(u.label, u)
    for u in [UnitarySpec(n) for n in "IXYZH"] + [UnitarySpec(r, np.pi / 3) for r in ("RX", "RY", "RZ")]
)


@pytest.mark.parametrize("state", ["PHI_PLUS", "PHI_MINUS", "PSI_PLUS", "PSI_MINUS"])
def test_exact_no_signalling_specified_operations_and_measurements(state):
    conds = SPEC_CONDITIONS + pauli_measurements()
    assert exact_no_signalling(BellSource(state), NoiseConfig(), conds, BASES).passed


def test_exact_no_signalling_random_rotations_followed_by_random_measurements():
    rng = np.random.default_rng(3)
    conds = [
        AliceCondition(
            f"c{i}",
            UnitarySpec(("RX", "RY", "RZ")[i % 3], float(rng.uniform(0, 2 * np.pi))),
            MeasurementBasis.from_bloch(rng.standard_normal(3), f"b{i}"),
        )
        for i in range(60)
    ]
    assert exact_no_signalling(BellSource(werner_p=0.1), NoiseConfig(), conds, BASES).passed


@pytest.mark.parametrize("engine_cls", [LocalEngine, CausalEngine])
def test_statistical_no_signalling_on_simulated_data(engine_cls):
    st = RngStreams(21)
    conds = SPEC_CONDITIONS + pauli_measurements()
    batch = engine_cls().generate(build_schedule(220_000, conds, BASES, st), st)
    check = statistical_no_signalling(batch.bob, batch.truth, alpha=1e-3)
    assert check.passed, check.summary
    assert abs(check.details["conditional_mutual_information_bits"]) < 1e-3
    assert check.details["max_equivalence_margin"] < 0.04


def test_validator_detects_a_deliberately_signalling_source():
    """Mutation test: the validator must catch a small leak, otherwise its 'pass' means nothing."""
    st = RngStreams(22)
    conds = SPEC_CONDITIONS[:2]
    leak = SyntheticLeakSource.alternating(LocalEngine(), epsilon=0.02, n_labels=2)
    batch = leak.generate(build_schedule(120_000, conds, BASES, st), st)
    assert batch.synthetic_leak and batch.source.startswith("SYNTHETIC_LEAK")
    check = statistical_no_signalling(batch.bob, batch.truth, alpha=1e-3)
    assert not check.passed
    assert max(check.details["p_values_holm"].values()) < 1e-6


def test_equivalence_bound_tightens_with_sample_size():
    margins = []
    for n in (20_000, 320_000):
        st = RngStreams(23).child(str(n))
        batch = LocalEngine().generate(build_schedule(n, SPEC_CONDITIONS[:2], BASES, st), st)
        margins.append(statistical_no_signalling(batch.bob, batch.truth).details["max_equivalence_margin"])
    assert margins[1] < margins[0] / 2
