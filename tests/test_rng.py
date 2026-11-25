import numpy as np
import pytest

from holo_quant.rng import STANDARD_STREAMS, RngStreams, _name_key


def test_same_seed_and_name_reproduce_stream():
    a = RngStreams(7).get("bob_meas").random(100)
    b = RngStreams(7).get("bob_meas").random(100)
    assert np.array_equal(a, b)


def test_different_names_and_seeds_give_different_streams():
    s = RngStreams(7)
    assert not np.array_equal(s.fresh("bob_meas").random(50), s.fresh("alice_meas").random(50))
    assert not np.array_equal(RngStreams(7).get("x").random(50), RngStreams(8).get("x").random(50))


def test_get_is_cached_and_fresh_restarts():
    s = RngStreams(1)
    g = s.get("bob_meas")
    assert s.get("bob_meas") is g
    first = g.random(5)
    assert np.array_equal(s.fresh("bob_meas").random(5), first)


def test_consuming_one_stream_does_not_shift_another():
    s1, s2 = RngStreams(3), RngStreams(3)
    s1.get("alice_meas").random(12345)  # Alice draws a lot in one run only
    assert np.array_equal(s1.get("bob_meas").random(100), s2.get("bob_meas").random(100))


def test_child_namespaces_are_independent_and_reproducible():
    root = RngStreams(5)
    a = root.child("train").get("bob_meas").random(20)
    b = root.child("test").get("bob_meas").random(20)
    c = RngStreams(5).child("train").get("bob_meas").random(20)
    assert not np.array_equal(a, b)
    assert np.array_equal(a, c)
    assert not np.array_equal(a, root.get("bob_meas").random(20))


def test_standard_stream_keys_are_distinct():
    keys = [_name_key(n) for n in STANDARD_STREAMS]
    assert len(set(keys)) == len(keys)


@pytest.mark.parametrize("bad", [-1, 1.5, "1", True])
def test_invalid_seed_rejected(bad):
    with pytest.raises(ValueError):
        RngStreams(bad)
