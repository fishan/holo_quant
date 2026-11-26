"""Controls of the QHKC pipeline. None of them is evidence for or against the physical hypothesis
except where stated; each tests a part of the pipeline.

* POSITIVE (synthetic, ``plant_signal``): a weak signal is written INTO Bob's data after the
  simulation, using Alice's hidden chips: with probability eps an active slot's outcome is replaced
  by the chip. The view is flagged ``synthetic=True``; it demonstrates the decoders' power only.
* TWO-PARTY (oracle, ``two_party_scores``): uses Alice's hidden outcomes, i.e. a classical channel.
  Shows that the key IS imprinted in the joint correlations - which Bob alone cannot evaluate.
* SENSITIVITY: ``operations.SENSITIVITY_FAMILIES`` (an operation on BOB's qubit, not available to
  Alice) - the no-signalling check and the decoders must detect it.
* NEGATIVE: decoy keys (unrelated to Alice's), within-frame shuffle of Bob's record (destroys the
  chip alignment, keeps counts), label permutation, periodic basis schedule (time artefacts).
"""
from __future__ import annotations

import numpy as np

from .keys import BinaryKeys, _generator, make_keys
from .model import AliceProgram, SeriesRecord
from .view import BobView, Protocol


def plant_signal(view: BobView, program: AliceProgram, eps: float, rng: np.random.Generator) -> BobView:
    """SYNTHETIC positive control: E[b' K(t)] = eps + (1 - eps) E[b K(t)] on active slots."""
    if not 0.0 <= eps <= 1.0:
        raise ValueError("eps must lie in [0, 1]")
    hit = program.active & (rng.random(len(view)) < eps)
    out = np.where(hit, program.chip, view.outcome).astype(np.int8)
    return BobView(view.slot, view.basis, out, view.basis_catalog, synthetic=True)


def orthogonal_decoys(keys: BinaryKeys, key_seed: int) -> BinaryKeys:
    """Decoy keys D0, D1 balanced inside each of the four (K0, K1) chip groups, hence
    |<D, K0>|, |<D, K1>| <= 4 / L (exactly 0 when every group has even size)."""
    out = []
    for name in ("D0", "D1"):
        g = _generator(key_seed, f"orthogonal-{name}")
        d = np.empty(keys.length, dtype=np.int8)
        for a in (1, -1):
            for b in (1, -1):
                idx = np.nonzero((keys.k0 == a) & (keys.k1 == b))[0]
                vals = np.resize(np.array([1, -1], dtype=np.int8), idx.size)
                d[idx] = g.permutation(vals)
        out.append(d)
    return BinaryKeys(out[0], out[1], int(key_seed), ("D0", "D1"))


def decoy_protocol(protocol: Protocol, key_seed: int, orthogonal: bool = True) -> Protocol:
    """Negative control: Bob uses keys that Alice never used. ``orthogonal`` decoys have (near) zero
    correlation with K0 and K1; independent random decoys correlate at ~1 / sqrt(L) (key cross-talk)."""
    keys = orthogonal_decoys(protocol.keys, key_seed) if orthogonal else make_keys(key_seed, protocol.frame_length, prefix="D")
    return Protocol(keys, protocol.n_slots, protocol.bob_bases)


def shuffle_within_frames(view: BobView, protocol: Protocol, rng: np.random.Generator) -> BobView:
    """Negative control: (basis, outcome) pairs permuted within every frame; slots unchanged."""
    order = np.arange(len(view))
    L = protocol.frame_length
    for f in range(len(view) // L):
        order[f * L:(f + 1) * L] = f * L + rng.permutation(L)
    return BobView(view.slot, view.basis[order], view.outcome[order], view.basis_catalog, view.synthetic)


def two_party_scores(record: SeriesRecord, protocol: Protocol, bob_basis: str = "Z") -> dict:
    """ORACLE (needs Alice's outcomes): T_s = mean a_t b_t K_s(t) over slots where Alice has an outcome
    and Bob measured ``bob_basis``. For the projective family (chip +1: Alice Z, chip -1: Alice X) on
    phi_plus, E[a b | Bob Z] = (1 + chip) / 2, so T_{true} ~ 1/2 and T_{other} ~ <K0, K1> / 2."""
    a = record.hidden.alice_outcome.astype(float)
    b = record.bob.outcome.astype(float)
    m = (a != 0) & (record.bob.basis == record.bob.basis_catalog.index(bob_basis))
    t = {s: float(np.mean((a * b * protocol.chip_of(s, record.bob.slot))[m])) if m.any() else 0.0 for s in (0, 1)}
    return {"T0": t[0], "T1": t[1], "delta": t[1] - t[0], "n": int(m.sum())}
