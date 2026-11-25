"""Stage 3: holographic backends (FHRR, HRR, Vectron) and the HoloEngine facade."""
import logging

import numpy as np
import pytest

from holo_quant.config import HolographicConfig
from holo_quant.holographic import (
    FHRRBackend,
    HoloEngine,
    HRRBackend,
    VectronBackend,
    VectronHoloEngine,
    load_external_holoengine,
)
from holo_quant.holographic.vectron import default_vectron_path

D = 2048
HAS_VECTRON = default_vectron_path().exists()
needs_vectron = pytest.mark.skipif(not HAS_VECTRON, reason="original Vectron engine not available")


def _cvec(rng, *shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


# ---------------------------------------------------------------------------- FHRR
def test_fhrr_binding_is_exactly_invertible():
    rng = np.random.default_rng(0)
    be = FHRRBackend(D)
    key = be.random_vector(rng)
    x = _cvec(rng, 5, D)
    assert np.allclose(np.abs(key), 1.0)
    assert np.allclose(be.unbind(be.bind(key, x), key), x)


def test_fhrr_keys_quasi_orthogonal_and_bundles_similar_to_members():
    rng = np.random.default_rng(1)
    be = FHRRBackend(D)
    keys = np.stack([be.random_vector(rng) for _ in range(8)])
    sims = be.similarity(keys[:, None, :], keys[None, :, :])
    off = sims[~np.eye(8, dtype=bool)]
    assert np.abs(off).max() < 5 / np.sqrt(D)
    bundle = be.bundle(keys)
    assert np.all(np.abs(be.similarity(keys, bundle) - 1 / np.sqrt(8)) < 0.1)


def test_permutation_is_invertible():
    rng = np.random.default_rng(2)
    be = FHRRBackend(D)
    v = be.random_vector(rng)
    assert np.allclose(be.permute(be.permute(v, 17), -17), v)
    assert abs(be.similarity(v, be.permute(v, 1))) < 5 / np.sqrt(D)


# ---------------------------------------------------------------------------- HRR
def test_hrr_preparation_preserves_real_inner_products():
    rng = np.random.default_rng(3)
    be = HRRBackend(D)
    x, y = _cvec(rng, D), _cvec(rng, D)
    assert np.isclose(be.inner(be.prepare(x), be.prepare(y)), np.real(np.vdot(y, x)))


def test_hrr_gaussian_unbinding_is_approximate_unitary_exact():
    rng = np.random.default_rng(4)
    x = HRRBackend(D).prepare(_cvec(rng, 20, D))
    gauss, unitary = HRRBackend(D), HRRBackend(D, unitary_keys=True)
    kg, ku = gauss.random_vector(rng), unitary.random_vector(rng)
    sim = gauss.similarity(gauss.unbind(gauss.bind(kg, x), kg), x)
    assert 0.6 < sim.mean() < 0.8                      # ~ 1/sqrt(2) for Gaussian keys
    assert np.allclose(unitary.unbind(unitary.bind(ku, x), ku), x)
    assert np.allclose(np.abs(np.fft.rfft(ku)), 1.0)


# ---------------------------------------------------------------------------- Vectron
def test_vectron_binding_is_phase_only_and_unbinding_recovers_whitened_item():
    rng = np.random.default_rng(5)
    be = VectronBackend(D)
    key = be.random_vector(rng)
    x = be.prepare(_cvec(rng, 4, D))
    bound = be.bind(key[None, :], x)
    assert np.allclose(np.abs(np.fft.fft(bound)), 1.0, atol=1e-6)
    assert np.allclose(be.unbind(bound, key), VectronHoloEngine.whiten(x), atol=1e-8)


@needs_vectron
def test_port_matches_the_original_vectron_engine():
    original = load_external_holoengine()
    rng = np.random.default_rng(6)
    k, v = rng.standard_normal(4096), rng.standard_normal((3, 4096))
    assert np.allclose(original.bind(k, v), VectronHoloEngine.bind(k, v))
    assert np.allclose(original.whiten(v), VectronHoloEngine.whiten(v))


@needs_vectron
def test_loading_the_original_does_not_configure_logging():
    root = logging.getLogger()
    before = (list(root.handlers), root.level)
    load_external_holoengine()
    assert (list(root.handlers), root.level) == before


@needs_vectron
def test_external_backend_equals_ported_backend():
    rng = np.random.default_rng(7)
    x = _cvec(rng, 3, D)
    ported, external = VectronBackend(D), VectronBackend(D, source="external")
    key = ported.random_vector(rng)
    a = ported.bind(key, ported.prepare(x))
    b = external.bind(key, external.prepare(x))
    assert np.allclose(a, b)


def test_missing_external_engine_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_external_holoengine(tmp_path / "nope.py")


# ---------------------------------------------------------------------------- HoloEngine facade
@pytest.mark.parametrize("backend", ["fhrr", "hrr", "vectron"])
def test_holo_engine_facade(backend):
    eng = HoloEngine.from_config(HolographicConfig(dimension=D, backend=backend))
    rng = np.random.default_rng(8)
    x = eng.encode(_cvec(rng, 3, D))
    assert x.shape == (3, eng.internal_dimension)
    assert np.allclose(eng.correlate(x, x[0])[0], 1.0)
    assert np.isclose(eng.energy(np.array(2.0 + 0j)), 4.0)
    with pytest.raises(ValueError):
        eng.encode(_cvec(rng, D + 1))


def test_invalid_holographic_config():
    with pytest.raises(ValueError):
        HolographicConfig(backend="optical")
    with pytest.raises(ValueError):
        HolographicConfig(response="loudness")
    with pytest.raises(ValueError):
        HolographicConfig(decay=0.0)
