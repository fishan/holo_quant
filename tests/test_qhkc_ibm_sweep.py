"""Search over all frequencies and delays: artificial records only."""
import numpy as np

from holo_quant.qhkc_ibm import sweep

PERIOD = 1.11656e-4


def made(seed, **k):
    return sweep.artificial(np.random.default_rng(seed), 4, 3, 300, PERIOD, **k)


def test_unknown_tone_is_found_at_its_frequency():
    r = sweep.search(made(1, hertz=1234.5, size=0.03), PERIOD)
    best = r["searches"]["tone plain"]["best"]
    assert r["p"] < 1e-6 and abs(best["frequency_hz"] - 1234.5) < 0.5 and r["p_by_search"]["echo"] > 0.001


def test_unknown_delay_is_found():
    r = sweep.search(made(2, delay=37, size=0.012), PERIOD)
    assert r["p"] < 1e-4 and abs(r["searches"]["echo plain"]["best"]["delay_ms"] - 37 * PERIOD * 1e3) < 1e-9


def test_controls_stay_silent():
    d = made(3, hertz=300.0, size=0.03)
    assert sweep.search(d, PERIOD, "product")["p"] > 0.01 and sweep.search(d, PERIOD, sham=True)["p"] > 0.01
    assert "ЕЩЁ НЕ" in sweep.CANDIDATE


def test_false_alarms():
    p = np.array([sweep.search(made(100 + k), PERIOD)["p"] for k in range(60)])
    assert (p < 0.01).sum() <= 3


def test_hum_of_the_chip_is_described_but_not_blamed_on_alice():
    d, rng = made(4), np.random.default_rng(5)
    out = []
    for bits, order in d:
        t = (np.arange(300) * 160 + np.arange(160)[:, None, None]) * PERIOD
        out.append((np.where(rng.random(bits.shape) < 0.05 * (1 + np.cos(2 * np.pi * 50 * t)), 1, bits).astype(np.uint8), order))
    assert abs(sweep.own_lines(out, PERIOD)[0]["frequency_hz"] - 50) < 0.3 and sweep.search(out, PERIOD)["p"] > 0.01
