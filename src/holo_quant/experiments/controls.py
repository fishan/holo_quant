"""Control sources (POSITIVE CONTROLS: deliberately broken, signalling sources).

* ``SyntheticLeakSource`` — Alice's hidden choice shifts Bob's local outcome probability,
  P(b = 0) = 0.5 + shift[label]: a leak in Bob's MARGINALS (visible to simple counting).
* ``SyntheticCorrelationLeak`` — Alice's choice changes only the SEQUENTIAL structure of Bob's
  outcomes (persistence of consecutive outcomes); every marginal stays exactly as in the base
  source, so per-window counts carry no information about the label.

These are the only code paths in the project allowed to read the hidden label when producing
Bob's data; every batch they make is flagged ``synthetic_leak=True``.

Purpose: measure the sensitivity of validators and decoders — a null result is only
meaningful if the same pipeline demonstrably detects a known effect of a given size.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..data.schemas import NO_CLICK, BobObservation, PairBatch
from ..quantum.engine import PairSource
from ..quantum.schedule import Schedule
from ..rng import RngStreams


class SyntheticLeakSource:
    synthetic_leak = True

    def __init__(self, base: PairSource, shifts: Sequence[float]) -> None:
        self.base = base
        self.shifts = np.asarray(shifts, dtype=float)
        if np.any(np.abs(self.shifts) > 0.5):
            raise ValueError("|shift| must not exceed 0.5")
        self.name = f"SYNTHETIC_LEAK[{base.name}]"

    @classmethod
    def alternating(cls, base: PairSource, epsilon: float, n_labels: int) -> "SyntheticLeakSource":
        """Shift +eps for even labels and -eps for odd labels."""
        return cls(base, [epsilon if i % 2 == 0 else -epsilon for i in range(n_labels)])

    def generate(self, schedule: Schedule, streams: RngStreams, series_id: str = "series") -> PairBatch:
        if len(self.shifts) < len(schedule.conditions):
            raise ValueError("need one shift per Alice condition")
        batch = self.base.generate(schedule, streams, series_id)
        u = streams.get("synthetic_leak").random(len(schedule))
        p0 = 0.5 + self.shifts[schedule.label]
        leaked = (u >= p0).astype(np.int8)
        leaked = np.where(batch.bob.outcome == NO_CLICK, NO_CLICK, leaked)
        bob = BobObservation(
            event_index=batch.bob.event_index,
            basis=batch.bob.basis,
            outcome=leaked,
            basis_catalog=batch.bob.basis_catalog,
        )
        return PairBatch(bob=bob, truth=batch.truth, diag=batch.diag, source=self.name, synthetic_leak=True)


def persistence_chain(outcome: np.ndarray, persistence: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Markov re-sampling of a 0/1 sequence (vectorised).

    For every position t >= 1, with probability |q_t| the output copies the previous OUTPUT
    (q_t > 0) or its negation (q_t < 0); otherwise it keeps the input outcome. If the input bits
    are i.i.d. fair coins, the output bits are fair coins as well and the agreement indicators
    [y_t == y_{t-1}] are i.i.d. Bernoulli(0.5 + q_t / 2).
    """
    b = np.asarray(outcome).astype(np.int64)
    q = np.asarray(persistence, dtype=float)
    n = b.size
    if n == 0:
        return b.astype(np.int8)
    copy = u < np.abs(q)
    copy[0] = False
    flip = (copy & (q < 0)).astype(np.int64)
    segment = np.cumsum(~copy) - 1                 # segment = maximal run started by a fresh bit
    starts = np.flatnonzero(~copy)
    f = np.cumsum(flip)
    parity = (f - f[starts][segment]) % 2          # flips accumulated since the segment start
    return ((b[starts][segment] + parity) % 2).astype(np.int8)


class SyntheticCorrelationLeak:
    """Alice's label sets the persistence q of Bob's consecutive outcomes (marginals unchanged).

    The chain runs over Bob's clicked events in event order; P(y_t = y_{t-1}) = 0.5 + q / 2 for
    an event whose label has persistence q. Lost events (no click) stay lost.
    """

    synthetic_leak = True

    def __init__(self, base: PairSource, persistence: Sequence[float]) -> None:
        self.base = base
        self.persistence = np.asarray(persistence, dtype=float)
        if np.any(np.abs(self.persistence) > 1.0):
            raise ValueError("|persistence| must not exceed 1")
        self.name = f"SYNTHETIC_CORRELATION_LEAK[{base.name}]"

    @classmethod
    def alternating(cls, base: PairSource, q: float, n_labels: int) -> "SyntheticCorrelationLeak":
        """Persistence +q for even labels and -q for odd labels."""
        return cls(base, [q if i % 2 == 0 else -q for i in range(n_labels)])

    def generate(self, schedule: Schedule, streams: RngStreams, series_id: str = "series") -> PairBatch:
        if len(self.persistence) < len(schedule.conditions):
            raise ValueError("need one persistence value per Alice condition")
        batch = self.base.generate(schedule, streams, series_id)
        u = streams.get("synthetic_leak").random(len(schedule))
        outcome = batch.bob.outcome.copy()
        clicked = np.flatnonzero(outcome != NO_CLICK)  # events are stored in event order
        q = self.persistence[schedule.label[clicked]]
        outcome[clicked] = persistence_chain(outcome[clicked], q, u[clicked])
        bob = BobObservation(
            event_index=batch.bob.event_index,
            basis=batch.bob.basis,
            outcome=outcome,
            basis_catalog=batch.bob.basis_catalog,
        )
        return PairBatch(bob=bob, truth=batch.truth, diag=batch.diag, source=self.name, synthetic_leak=True)
