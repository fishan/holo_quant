"""Pair sources: turn a Schedule into a PairBatch.

Two independent quantum sampling engines are provided and must agree:

* ``LocalEngine`` — Bob's outcome is drawn from HIS reduced state rho_B = Tr_A(rho) with his
  own stream; Alice's outcome (if she measures) is drawn afterwards from P(a | b). Bob's data
  are therefore a function of (rho_B, his basis, his randomness) only: no-signalling is
  structural. This is the default data engine.
* ``CausalEngine`` — textbook order: Alice measures, the pair collapses (Lueders rule), Bob
  measures his collapsed state. No-signalling is NOT built in here; it is tested.

Both give the joint law P(a, b) = P(b) P(a|b) = P(a) P(b|a); tests check this exactly
(probability tables) and statistically (samples).

Physical order inside one pair: source -> static channels on A and B -> per-pair random phase
on A and B -> Alice's local unitary -> measurements -> classical detector effects.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from ..config import NoiseConfig
from ..data.schemas import NO_CLICK, AliceRecord, BobObservation, Diagnostics, GroundTruth, PairBatch
from ..rng import RngStreams
from .alice import AliceStation
from .bob import BobStation
from .channels import side_channel
from .detectors import DetectorModel
from .gates import rz
from .linalg import CDTYPE
from .schedule import AliceCondition, Schedule
from .sources import BellSource
from .state import QuantumState


@runtime_checkable
class PairSource(Protocol):
    """Anything that produces pairs: quantum engines, classical LHV models, real-data adapters."""

    name: str
    synthetic_leak: bool

    def generate(self, schedule: Schedule, streams: RngStreams, series_id: str = "series") -> PairBatch: ...


@dataclass
class EventTables:
    """Per-event probability tables computed from the quantum state."""

    p_bob: np.ndarray               # (n, 2)
    rho_b: np.ndarray               # (n, 2, 2)
    p_alice: np.ndarray             # (n, 2)
    p_joint: np.ndarray             # (n, 2, 2)
    p_bob_given_alice: np.ndarray   # (n, 2, 2)

    @classmethod
    def empty(cls, n: int) -> "EventTables":
        return cls(
            p_bob=np.full((n, 2), np.nan),
            rho_b=np.full((n, 2, 2), np.nan, dtype=CDTYPE),
            p_alice=np.full((n, 2), np.nan),
            p_joint=np.full((n, 2, 2), np.nan),
            p_bob_given_alice=np.full((n, 2, 2), np.nan),
        )


def assemble_batch(
    schedule: Schedule,
    *,
    alice_observed: np.ndarray,
    bob_observed: np.ndarray,
    diagnostics: dict[str, np.ndarray],
    series_id: str,
    source_name: str,
    synthetic_leak: bool = False,
) -> PairBatch:
    """Split everything a source produced into the three separated data layers."""
    n = len(schedule)
    u_idx, u_cat, b_idx, b_cat = schedule.alice_arrays()
    bob = BobObservation(
        event_index=np.arange(n, dtype=np.int64),
        basis=schedule.bob_basis,
        outcome=bob_observed,
        basis_catalog=tuple(b.name for b in schedule.bob_bases),
    )
    alice = AliceRecord(unitary=u_idx, unitary_catalog=u_cat, basis=b_idx, basis_catalog=b_cat, outcome=alice_observed)
    truth = GroundTruth(
        alice=alice,
        block_id=schedule.block_id,
        label=schedule.label,
        label_names=tuple(c.name for c in schedule.conditions),
        series_id=series_id,
    )
    return PairBatch(bob=bob, truth=truth, diag=Diagnostics(**diagnostics), source=source_name, synthetic_leak=synthetic_leak)


class QuantumEngine:
    name = "quantum_engine"
    synthetic_leak = False

    def __init__(self, source: BellSource | None = None, noise: NoiseConfig | None = None, chunk_size: int = 65_536) -> None:
        self.source = source or BellSource()
        self.noise = noise or NoiseConfig()
        self.chunk_size = int(chunk_size)
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self._kraus_a = side_channel(self.noise.alice)
        self._kraus_b = side_channel(self.noise.bob)

    # ------------------------------------------------------------------ state preparation
    def base_state(self) -> QuantumState:
        """Source state after the static transmission channels (before per-pair noise)."""
        state = self.source.create_pair()
        if self._kraus_a is not None:
            state = state.apply_local_channel(self._kraus_a, 0)
        if self._kraus_b is not None:
            state = state.apply_local_channel(self._kraus_b, 1)
        return state.validate()

    def _phase_angles(self, streams: RngStreams, side: str, n: int) -> np.ndarray | None:
        sigma = getattr(self.noise, side).phase_sigma
        if sigma == 0:
            return None
        return streams.get("noise_A" if side == "alice" else "noise_B").normal(0.0, sigma, size=n)

    def event_tables(self, schedule: Schedule, phi_a: np.ndarray | None = None, phi_b: np.ndarray | None = None) -> EventTables:
        n = len(schedule)
        tables = EventTables.empty(n)
        base = self.base_state()
        n_bob = len(schedule.bob_bases)
        key = schedule.label.astype(np.int64) * n_bob + schedule.bob_basis.astype(np.int64)
        per_pair = phi_a is not None or phi_b is not None
        for k in np.unique(key):
            idx = np.flatnonzero(key == k)
            condition = schedule.conditions[int(k // n_bob)]
            bob_basis = schedule.bob_bases[int(k % n_bob)]
            chunks = [idx[i : i + self.chunk_size] for i in range(0, len(idx), self.chunk_size)] if per_pair else [idx]
            for sub in chunks:
                state = base
                if phi_a is not None:
                    state = state.apply_local_unitary(rz(phi_a[sub]), 0)
                if phi_b is not None:
                    state = state.apply_local_unitary(rz(phi_b[sub]), 1)
                state = AliceStation.apply(state, condition.unitary)
                self._fill(tables, sub, state, condition, bob_basis)
        return tables

    @staticmethod
    def _fill(tables: EventTables, sub: np.ndarray, state: QuantumState, condition: AliceCondition, bob_basis) -> None:
        rho_b = BobStation.reduced_state(state)
        tables.rho_b[sub] = rho_b
        tables.p_bob[sub] = BobStation.outcome_probabilities(rho_b, bob_basis)
        if condition.basis is not None:
            p_a, rho_b_given_a = AliceStation.conditional_bob_states(state, condition.basis)
            tables.p_alice[sub] = p_a
            tables.p_bob_given_alice[sub] = BobStation.outcome_probabilities(rho_b_given_a, bob_basis)
            tables.p_joint[sub] = state.joint_probabilities(condition.basis, bob_basis)

    # ------------------------------------------------------------------ sampling
    def _sample(self, tables: EventTables, measured: np.ndarray, alice: AliceStation, bob: BobStation) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def generate(self, schedule: Schedule, streams: RngStreams, series_id: str = "series") -> PairBatch:
        n = len(schedule)
        phi_a = self._phase_angles(streams, "alice", n)
        phi_b = self._phase_angles(streams, "bob", n)
        tables = self.event_tables(schedule, phi_a, phi_b)
        alice = AliceStation(streams, DetectorModel.from_side_noise(self.noise.alice))
        bob = BobStation(streams, DetectorModel.from_side_noise(self.noise.bob))
        measured = schedule.alice_measures()
        a_true, b_true = self._sample(tables, measured, alice, bob)
        b_obs = bob.detect(b_true)
        a_obs = alice.detect(a_true)
        diagnostics = {
            "p_bob": tables.p_bob,
            "p_alice": tables.p_alice,
            "p_joint": tables.p_joint,
            "p_bob_given_alice": tables.p_bob_given_alice,
            "rho_b": tables.rho_b,
            "bob_true_outcome": b_true,
            "alice_true_outcome": a_true,
        }
        return assemble_batch(
            schedule,
            alice_observed=a_obs,
            bob_observed=b_obs,
            diagnostics=diagnostics,
            series_id=series_id,
            source_name=self.name,
        )


class LocalEngine(QuantumEngine):
    """Bob first, from his reduced state only; Alice from the conditional P(a | b)."""

    name = "local_engine"

    def _sample(self, tables, measured, alice, bob):
        n = len(measured)
        rows = np.arange(n)
        b_true = bob.sample(tables.p_bob)
        p_ab = tables.p_joint[rows, :, b_true]                       # (n, 2): P(a, b_true)
        denom = np.maximum(tables.p_bob[rows, b_true], 1e-300)[:, None]
        p_a_given_b = np.where(measured[:, None], p_ab / denom, 0.5)
        p_a_given_b = np.where(measured[:, None], p_a_given_b / p_a_given_b.sum(axis=1, keepdims=True), 0.5)
        a_true = alice.sample(p_a_given_b)
        a_true = np.where(measured, a_true, NO_CLICK).astype(np.int8)
        return a_true, b_true


class CausalEngine(QuantumEngine):
    """Alice first (Lueders collapse), then Bob measures his collapsed state."""

    name = "causal_engine"

    def _sample(self, tables, measured, alice, bob):
        n = len(measured)
        rows = np.arange(n)
        p_a = np.where(measured[:, None], tables.p_alice, 0.5)
        a_true = alice.sample(p_a)
        a_idx = np.where(measured, a_true, 0)
        p_b = np.where(measured[:, None], tables.p_bob_given_alice[rows, a_idx], tables.p_bob)
        b_true = bob.sample(p_b)
        a_true = np.where(measured, a_true, NO_CLICK).astype(np.int8)
        return a_true, b_true


ENGINES: dict[str, type[QuantumEngine]] = {"local": LocalEngine, "causal": CausalEngine}


def make_engine(kind: str, source: BellSource | None = None, noise: NoiseConfig | None = None) -> QuantumEngine:
    try:
        cls = ENGINES[kind]
    except KeyError:
        raise ValueError(f"unknown engine {kind!r}; available: {tuple(ENGINES)}") from None
    return cls(source, noise)
