import numpy as np
import pytest

from holo_quant.analysis.correlations import chsh_from_table, correlations_by_label
from holo_quant.classical import BlochVectorLHV, InstructionSetLHV
from holo_quant.config import NoiseConfig
from holo_quant.quantum import BellSource, LocalEngine, build_schedule
from holo_quant.quantum import theory
from holo_quant.rng import RngStreams

(A0, A1), (B0, B1) = theory.chsh_settings()


def _simulate(source, n=200_000, seed=41):
    st = RngStreams(seed)
    batch = source.generate(build_schedule(n, (A0, A1), (B0, B1), st), st)
    corr = correlations_by_label(batch.bob, batch.truth)
    return chsh_from_table(corr["E"], corr["se"])


def test_quantum_chsh_theory_is_tsirelson_bound():
    assert np.isclose(theory.chsh_value(BellSource(), NoiseConfig(), (A0, A1), (B0, B1)), 2 * np.sqrt(2))


def test_quantum_chsh_simulation():
    s, se = _simulate(LocalEngine())
    assert abs(s - 2 * np.sqrt(2)) < 5 * se
    assert (s - 2) / se > 20


@pytest.mark.parametrize("p", [0.0, 0.01, 0.05, 0.1, 0.2, 0.3])
def test_chsh_under_bob_depolarizing(p):
    s = theory.chsh_value(BellSource(), NoiseConfig.bob_only(depolarizing=p), (A0, A1), (B0, B1))
    assert np.isclose(s, 2 * np.sqrt(2) * (1 - p))
    assert (s > 2) == (p < 1 - 1 / np.sqrt(2))


def test_violation_disappears_at_p_03_in_simulation():
    noise = NoiseConfig.bob_only(depolarizing=0.3)
    s, se = _simulate(LocalEngine(noise=noise), seed=42)
    assert abs(s - 2 * np.sqrt(2) * 0.7) < 5 * se
    assert s < 2 + 3 * se


def test_lhv_chsh_does_not_exceed_classical_bound():
    s, se = _simulate(BlochVectorLHV())
    assert abs(s - 2.0) < 5 * se


def test_instruction_set_model_rejects_non_pauli_settings():
    st = RngStreams(1)
    with pytest.raises(ValueError):
        InstructionSetLHV().generate(build_schedule(100, (A0, A1), (B0, B1), st), st)
