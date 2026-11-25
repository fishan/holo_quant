"""Analysis-side helpers that join Bob's windows with hidden labels AFTER encoding.

These functions read ``GroundTruth`` and therefore live in ``analysis``: they decide which
windows train which cube and what the evaluation labels are. Nothing here is visible to the
encoder or the cubes.
"""
from __future__ import annotations

import numpy as np

from ..data.schemas import BobObservation, GroundTruth, PairBatch


def reindexed(bob: BobObservation, index) -> BobObservation:
    """Sub-record with consecutive event indices (a new, self-contained observation stream)."""
    sel = bob.select(index)
    return BobObservation(np.arange(len(sel), dtype=np.int64), sel.basis, sel.outcome, sel.basis_catalog)


def conditional_observation(batch: PairBatch, *, labels=None, alice_outcome: int | None = None) -> BobObservation:
    """Bob's events of the selected Alice conditions / outcome, re-indexed.

    Selecting by ``alice_outcome`` requires Alice's classical data: the result is CONDITIONAL data.
    Selecting only by ``labels`` (Alice's hidden choice) gives the UNCONDITIONAL view of each choice.
    """
    mask = np.ones(len(batch), dtype=bool)
    if labels is not None:
        mask &= np.isin(batch.truth.label, np.atleast_1d(labels))
    if alice_outcome is not None:
        mask &= batch.truth.alice.outcome == alice_outcome
    return reindexed(batch.bob, np.flatnonzero(mask))


def window_labels(truth: GroundTruth, window_ids: np.ndarray, window_size: int) -> np.ndarray:
    """Hidden label of each window (block design); -1 if a window mixes conditions."""
    w = int(window_size)
    ids = np.asarray(window_ids, dtype=np.int64)
    labels = truth.label.astype(np.int64)
    starts = ids * w
    if len(ids) and starts.max() + w > len(labels):
        raise ValueError("window ids exceed the recorded events")
    block = labels[starts[:, None] + np.arange(w)[None, :]]
    uniform = np.all(block == block[:, :1], axis=1)
    return np.where(uniform, block[:, 0], -1)
