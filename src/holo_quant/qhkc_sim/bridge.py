"""Bridge v2 -> v1 decoders: Bob's v2 records as a v1 ``BobView`` for the matched filter (MF) and
the key-driven HoloCube (KH) of QHKC.

This is the ONLY module of qhkc_sim that imports the v1 QHKC package (it is whitelisted in the
independence test); the physics of v2 never imports v1.

Keyed pair stream (as in v1 ``pair_stream``): a fresh pair per slot; at slot i Alice performs
action ``plus`` if the chip K_y(i) = +1 and ``minus`` if it is -1 (y = the series' symbol); Bob
measures in a basis drawn uniformly from (X, Y, Z) by his own generator. Bob's view keeps only
(slot, basis, outcome). The joint-law index of every slot (Alice's record included) is returned
separately, for the Monte Carlo audit only.

Samplers (audit 2026-12):
* ``"bob_first"`` (default): Bob's outcome is drawn from HIS OWN generator by inverse CDF of his
  marginal p(b | Alice's action, basis) computed by the model; Alice's record is then drawn from
  the source generator conditionally on Bob's outcome. The joint law is exactly the model's. The
  only path from Alice's choice to Bob's record is the physical marginal: when it does not depend
  on her action, Bob's records are BIT-FOR-BIT the same for every key (tested).
* ``"joint_v1"`` (used by the S3 / S6 runs up to commit 057abe6, kept to reproduce them): one
  uniform per slot from the source generator, inverse CDF of the JOINT law. Bob's marginal is
  correct, but each realisation of Bob's outcome is a deterministic function of (Alice's chip,
  source uniform); with the seed, which determines the source uniforms, the key can be read off
  Bob's records although no physics carries it. A simulation artefact, not physics -- see
  docs/qhkc_sim/AUDIT.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from ..qhkc import decoders as _dec
from ..qhkc.key_holocube import KeyHoloCubeConfig, KeyHoloCubeDecoder
from ..qhkc.keys import BinaryKeys, make_keys
from ..qhkc.stats import auc_summary, holm
from ..qhkc.view import BobView, Protocol as KeyProtocol
from .sampling import draw

BASES = ("X", "Y", "Z")
SAMPLERS = ("bob_first", "joint_v1")
__all__ = ["BASES", "SlotLaw", "key_protocol", "keyed_series", "decode", "auc_summary", "holm", "KeyHoloCubeConfig"]


@dataclass
class SlotLaw:
    """Exact joint law of one slot for one Alice action and one Bob basis."""

    records: list            # [(alice record, bob outcome index)]
    p: np.ndarray

    def bob_plus(self) -> float:
        return float(sum(pi for (a, b), pi in zip(self.records, self.p) if b == 0))


def key_protocol(key_seed: int, length: int, n_slots: int) -> KeyProtocol:
    return KeyProtocol(make_keys(key_seed, length), n_slots, BASES)


def keyed_series(laws: Mapping[str, Sequence[SlotLaw]], keys: BinaryKeys, symbol: int, n_slots: int,
                 rng_bob: np.random.Generator, rng_source: np.random.Generator, *,
                 sampler: str = "bob_first") -> tuple[BobView, dict]:
    """One series: Bob's view and the hidden audit record. ``laws[action][basis index]``."""
    if sampler not in SAMPLERS:
        raise ValueError(f"sampler must be one of {SAMPLERS}")
    chips = keys.chips(symbol)[np.arange(n_slots) % keys.length]
    action = np.where(chips > 0, "plus", "minus")
    basis = rng_bob.integers(0, len(BASES), n_slots)
    if sampler == "joint_v1":
        u = rng_source.random(n_slots)
    else:
        u_bob = rng_bob.random(n_slots)          # Bob's own randomness: never sees Alice's choice
        u_src = rng_source.random(n_slots)
    outcome = np.empty(n_slots, dtype=np.int8)
    index = np.empty(n_slots, dtype=np.int64)
    for act in ("plus", "minus"):
        for bi in range(len(BASES)):
            m = (action == act) & (basis == bi)
            if not m.any():
                continue
            law = laws[act][bi]
            if sampler == "joint_v1":
                idx = draw(law.p, u[m])
                index[m] = idx
                outcome[m] = np.array([1 if law.records[k][1] == 0 else -1 for k in idx], dtype=np.int8)
                continue
            b_idx = np.where(u_bob[m] < law.bob_plus(), 0, 1)          # Bob's marginal only
            outcome[m] = np.where(b_idx == 0, 1, -1).astype(np.int8)
            sub = np.flatnonzero(m)
            for bv in (0, 1):
                sel = b_idx == bv
                if not sel.any():
                    continue
                ks = np.array([k for k, (_, b) in enumerate(law.records) if b == bv])
                pc = law.p[ks] / law.p[ks].sum()
                index[sub[sel]] = ks[draw(pc, u_src[sub[sel]])]
    view = BobView(np.arange(n_slots), basis.astype(np.uint8), outcome, BASES)
    return view, {"action": action, "basis": basis, "index": index}


def decode(views: Sequence[BobView], protocol: KeyProtocol, symbols: Sequence[int],
           kh_config: KeyHoloCubeConfig | None = None) -> dict:
    """MF (mf_delta and per-basis), key-free marginal and KH scores, with AUC summaries."""
    y = np.asarray(symbols, dtype=int)
    mf = _dec.score_series(views, protocol)
    kh = KeyHoloCubeDecoder(protocol, kh_config or KeyHoloCubeConfig()).decode_many(views)
    scores = {"mf_delta": mf["mf_delta"], "marginal_mean": mf["marginal_mean"], "kh_delta": kh["delta"],
              "mf_energy": mf["mf_energy"]}        # sign-free v1 statistic (post hoc in S3, see the config)
    return {k: {"auc": auc_summary(v, y), "mean": float(np.mean(v))} for k, v in scores.items()} | {
        "_scores": {k: v.tolist() for k, v in scores.items()}}
