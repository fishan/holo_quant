"""Re-analysis of the published IBM records: reader, link statistics, error model. The archives are optional (not in git)."""
import csv
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from holo_quant.qhkc_ibm import records, study

DATA = Path(__file__).resolve().parents[1] / "datasets" / "external_qhkc" / "ibm_nosignal"


def experiment(rng, shift, jobs=30, shots=20000, drift=0.0):
    own, speaker = (np.array([rng.permutation(np.repeat([0, 1], 50)) for _ in range(jobs)]) for _ in range(2))
    p = 0.5 + drift * rng.normal(size=(jobs, 1)) + np.where(speaker == 0, np.where(own == 0, *shift), 0)
    return rng.binomial(shots, p) / shots, own, speaker


def test_contrast_recovers_shifts_and_ignores_drift_between_jobs():
    rng = np.random.default_rng(5381)
    x, own, speaker = experiment(rng, (0.004, -0.002), drift=0.05)
    shift, var = study.contrast(x, own, speaker)
    assert np.all(np.abs(shift - [0.004, -0.002]) < 4 * np.sqrt(var)) and np.all(np.sqrt(var) < 3.5e-4)
    z = np.array([(lambda s, v: s / np.sqrt(v))(*study.contrast(*experiment(rng, (0, 0), drift=0.05))) for _ in range(200)])
    assert 0.85 < z.std() < 1.15


def test_schedule_is_heard_only_when_there_is_a_shift():
    rng = np.random.default_rng(5382)
    assert study.heard(*experiment(rng, (0.01, 0.01))) > 0.95
    assert abs(study.heard(*experiment(rng, (0, 0))) - 0.5) < 0.06


def test_outcome_dependent_reading_error_mimics_a_signal_only_with_entanglement():
    """Bob's reading flips more often when Alice's outcome is 1; Alice's setting changes the correlation, never Bob's true statistics."""
    eps = 0.01
    joint = lambda e: np.array([[1 + e, 1 - e], [1 - e, 1 + e]]) / 4                     # noqa: E731   P(Alice, Bob) with correlation e
    read_zero = lambda e: joint(e)[0, 0] + joint(e)[1, 0] * (1 - eps)                    # noqa: E731   0 is misread as 1 only if Alice has 1
    assert joint(0.7)[:, 0].sum() == pytest.approx(joint(-0.7)[:, 0].sum())
    assert read_zero(0.7) - read_zero(-0.7) == pytest.approx(eps * 1.4 / 4)


def test_reader_orders_columns_and_pairs(tmp_path):
    rows = [["", "10", "01", "00", "11", "i", "q"], [0, 1, 2, 3, 4, 1, 0], [1, 5, 1, 2, 2, 2, 1]]
    text = io.StringIO()
    csv.writer(text).writerows(rows)
    (tmp_path / "r").mkdir()
    with zipfile.ZipFile(tmp_path / "r" / "x.zip", "w") as z:
        z.writestr("x/results_tests_0.csv", text.getvalue())
    r = records.read(tmp_path, "r", "x")
    assert r.setting[0, 0].tolist() == [[1, 0], [0, 1]] and r.shots == 10
    assert np.allclose(r.zeros[0, 0], [[(1 + 3) / 10, (2 + 3) / 10], [(5 + 2) / 10, (1 + 2) / 10]])      # right bit: Alice, left bit: Bob
    assert np.allclose(r.corr[0, 0], [(7 - 3) / 10, (4 - 6) / 10])


def test_distance():
    near = {0: {1}, 1: {0, 2}, 2: {1}, 3: set()}
    assert records.distance(near, 0, 2) == 2 and records.distance(near, 0, 3) == 99 and records.distance(near, 1, 1) == 0


@pytest.mark.skipif(not (DATA / records.OLD).exists(), reason="the published archives are not downloaded")
def test_published_numbers_are_reproduced():
    record, archive, summary, pairs = records.SETS["kyoto", "a"]
    r = records.read(DATA, record, archive)
    assert np.array_equal(records.differences(r.counts), records.published(DATA, record, summary)) and len(pairs) == r.zeros.shape[2]
    f, near = records.chip(DATA, record, "kyoto")
    assert abs(f[55] - f[67] - 0.77) < 0.02 and records.distance(near, 55, 67) == 2                        # the article's table: 0.77 MHz
