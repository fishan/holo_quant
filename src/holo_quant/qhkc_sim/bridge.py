"""Bridge v2 -> v1 decoders: Bob's v2 records as a v1 ``BobView`` for the matched filter (MF) and
the key-driven HoloCube (KH) of QHKC.

This is the ONLY module of qhkc_sim that imports the v1 QHKC package (it is whitelisted in the
independence test); the physics of v2 never imports v1.

Keyed pair stream (as in v1 ``pair_stream``): a fresh pair per slot; at slot i Alice performs
action ``plus`` if the chip K_y(i) = +1 and ``minus`` if it is -1 (y = the series' symbol); Bob
measures in a basis drawn uniformly from (X, Y, Z) by his own generator. Each slot's joint outcome
(Alice's record, Bob's outcome) is drawn from the model's exact joint law; Bob's view keeps only
(slot, basis, outcome). The joint-law index of every slot (Alice's record included) is returned
separately, for the Monte Carlo audit only.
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
                 rng_bob: np.random.Generator, rng_source: np.random.Generator) -> tuple[BobView, dict]:
    """One series: Bob's view and the hidden audit record. ``laws[action][basis index]``."""
    chips = keys.chips(symbol)[np.arange(n_slots) % keys.length]
    action = np.where(chips > 0, "plus", "minus")
    basis = rng_bob.integers(0, len(BASES), n_slots)
    u = rng_source.random(n_slots)
    outcome = np.empty(n_slots, dtype=np.int8)
    index = np.empty(n_slots, dtype=np.int64)
    for act in ("plus", "minus"):
        for bi in range(len(BASES)):
            m = (action == act) & (basis == bi)
            if not m.any():
                continue
            law = laws[act][bi]
            idx = draw(law.p, u[m])
            index[m] = idx
            outcome[m] = np.array([1 if law.records[k][1] == 0 else -1 for k in idx], dtype=np.int8)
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
