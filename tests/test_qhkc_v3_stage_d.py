"""Stage D of the v3 validation: the de Broglie-Bohm model."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from holo_quant.qhkc_sim.categories import EXPLICIT_CHANNEL
from holo_quant.qhkc_sim.models.bohm import NO_MAGNET, Magnet, SternGerlachPair, ensemble

SINGLET = np.array([0, 1, -1, 0]) / math.sqrt(2)
A, B = Magnet(0.7, 0.4), Magnet(2.0, -1.1, start=1.5)
X, Y, Z = np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0]).astype(complex)


def config():
    return json.loads((Path(__file__).resolve().parents[1] / "configs" / "qhkc_sim_v3_stage_d.json").read_text(encoding="utf-8"))


def explicit_psi(m, ra, rb, t):
    out = 0
    (pa, da), (pb, db) = m.alice.motion(t), m.bob.motion(t)
    a, b = m.alice.frame()[2], m.bob.frame()[2]
    for i, s in enumerate((1, -1)):
        for j, r in enumerate((1, -1)):
            ea, eb = ra - s * da * a, rb - r * db * b
            out = out + m.c[i, j] * np.exp(-(ea @ ea + eb @ eb) / (4 * (1 + 0.5j * t)) + 1j * (s * pa * (a @ ra) + r * pb * (b @ rb))) \
                * np.kron(m.alice.spinors()[:, i], m.bob.spinors()[:, j])
    return out


@pytest.mark.parametrize("law", ["convective", "spin_current"])
def test_velocity_is_the_guidance_law_of_the_explicit_wave_function(law):
    rng = np.random.default_rng(5387)
    chi = rng.normal(size=4) + 1j * rng.normal(size=4)
    m, t, e = SternGerlachPair(chi / np.linalg.norm(chi), A, B, law), 1.9, 1e-4
    for _ in range(5):
        x, w = rng.normal(size=(1, 2, 3)), m.width(t)
        lab = np.stack([x[0, 0] @ m.alice.frame(), x[0, 1] @ m.bob.frame()]) * w
        v = (m.velocity(x, t)[0] + x[0] * m.spreading(t)) * w
        v = np.stack([v[0] @ m.alice.frame(), v[1] @ m.bob.frame()])
        p0 = explicit_psi(m, *lab, t)
        rho, ref = np.vdot(p0, p0).real, np.zeros((2, 3))
        for k in range(2):
            g = np.zeros((3, 3))
            for d in range(3):
                q = lab.copy()
                q[k, d] += e
                pp = explicit_psi(m, *q, t)
                q[k, d] -= 2 * e
                pm = explicit_psi(m, *q, t)
                ref[k, d] = np.vdot(p0, (pp - pm) / (2 * e)).imag / rho
                for i, s in enumerate((X, Y, Z)):
                    op = np.kron(s, np.eye(2)) if k == 0 else np.kron(np.eye(2), s)
                    g[d, i] = (np.vdot(pp, op @ pp) - np.vdot(pm, op @ pm)).real / (2 * e)
            if law == "spin_current":
                ref[k] += np.array([g[1, 2] - g[2, 1], g[2, 0] - g[0, 2], g[0, 1] - g[1, 0]]) / (2 * rho)
        assert np.abs(ref - v).max() < 1e-6


def test_grid_solution_agrees():
    from holo_quant.qhkc_ref.bohm_grid import pauli_grid

    b = Magnet(2.0, -1.1, start=0.0)
    m = SternGerlachPair(SINGLET, A, b)
    r0 = ensemble(40, np.random.default_rng(5388))
    f = lambda t: 8.0 if t < 0.5 else 0.0                                            # noqa: E731
    g = pauli_grid(SINGLET, A.frame()[2], b.frame()[2], f, f, 1.2, half_width=16, n=128, particles=m.to_frames(r0)[:, :, 2])
    qa, qb = np.meshgrid(g["q"], g["q"], indexing="ij")
    assert np.abs(g["rho"] - m.density(qa, qb, 1.2)).max() < 1e-6
    assert np.abs(m.run(r0, 1.2)["x"][:, :, 2] * m.width(1.2) - g["particles"]).max() < 5e-3


def test_equilibrium_hides_the_channel_and_nonequilibrium_shows_it():
    from holo_quant.qhkc_v3 import stage_d as s

    c, rng = config(), np.random.default_rng(5389)
    axis = Magnet(*np.radians(c["bob"])).frame()[2]
    freq = {}
    for shift in (0.0, 1.0):
        r0 = ensemble(4000, rng, shift_b=shift * axis)
        for option in (None, c["bob"]):
            m = s.pair(c, "singlet", option, "A first")
            p = float(np.mean(m.run(r0, c["t_end"], 0.05)["outcomes"][:, 1] > 0))
            assert abs(p - s.bob_probability(m, shift_b=shift * axis)) < 0.035
            freq[shift, option is None] = p
    assert abs(freq[0.0, True] - freq[0.0, False]) < 0.05 < 0.2 < freq[1.0, True] - freq[1.0, False]


def test_channel_is_declared_and_its_removal_silences_bob():
    m = SternGerlachPair(SINGLET, A, Magnet(2.0))
    assert m.category == EXPLICIT_CHANNEL and m.describe()["channels"][0]["kind"] == "nonlocal_guidance"
    r0 = ensemble(500, np.random.default_rng(5390), shift_b=(0.3, 0.2, 0.5))
    out = [SternGerlachPair(SINGLET, a, Magnet(2.0), "local").run(r0, 8.0, 0.05)["outcomes"][:, 1] for a in (NO_MAGNET, A)]
    assert (out[0] == out[1]).all() and SternGerlachPair(SINGLET, A, Magnet(2.0), "local").category == 1
    with pytest.raises(ValueError):
        SternGerlachPair(SINGLET, law="unknown")
