"""Alice's programs (scenarios C0-C5) and the two simulators of the standard quantum model.

Time is discrete: in slot t Alice applies one instrument to her qubit (or nothing) and Bob
performs one measurement on his. Two physical layouts:

* ``pair_stream`` - a fresh entangled pair in every slot (vectorised; exact joint table per slot);
* ``register``    - ONE persistent entangled pair for the whole series (optionally re-prepared every
  ``refresh`` slots): sequential operations, Bob's (weak) measurements with back-action, state
  updated by the Kraus rule after every event. Pure time-ordered sampling of all outcomes.

Neither simulator assumes no-signalling: Bob's outcome is drawn from the JOINT state after (or,
with ``order='bob_first'``, before) Alice's instrument, Alice's outcome is drawn too and stored
in the hidden record. Every slot consumes exactly one uniform number of Alice's stream and one
of Bob's, whatever Alice does, so stream consumption carries no information.

The record is split at the source: ``SeriesRecord.bob`` (``BobView``, everything Bob has) and
``SeriesRecord.hidden`` (Alice's program, chips, instruments and outcomes).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..rng import RngStreams
from .operations import Instrument, bob_measurements, chip_instruments, source_state
from .view import BobView, Protocol

TRACE_INDEX = np.array([0, 5, 10, 15])     # diagonal of a row-major vectorised 4x4 matrix
SCENARIOS = ("C0", "C1", "C2", "C3", "C4", "C5")


# --------------------------------------------------------------------------- Alice's program
@dataclass(frozen=True, eq=False)
class AliceProgram:
    """HIDDEN: Alice's symbol per frame (-1 = idle), activity and chip per slot."""

    scenario: str
    symbols: np.ndarray
    active: np.ndarray
    chip: np.ndarray

    def instrument_index(self) -> np.ndarray:
        """0 idle, 1 chip +1, 2 chip -1 (index into ``chip_instruments``)."""
        return np.where(~self.active, 0, np.where(self.chip > 0, 1, 2)).astype(np.int8)


def make_program(protocol: Protocol, scenario: str, symbols, active=None) -> AliceProgram:
    symbols = np.asarray(symbols, dtype=np.int8)
    if symbols.shape != (protocol.n_frames,) or not np.all(np.isin(symbols, (-1, 0, 1))):
        raise ValueError("one symbol (0, 1 or -1 = idle) per frame is required")
    slots = np.arange(protocol.n_slots)
    sym_t = symbols[slots // protocol.frame_length]
    act = sym_t >= 0 if active is None else (np.asarray(active, dtype=bool) & (sym_t >= 0))
    chip = np.where(sym_t == 1, protocol.keys.k1[slots % protocol.frame_length],
                    protocol.keys.k0[slots % protocol.frame_length]).astype(np.int8)
    chip = np.where(act, chip, 0).astype(np.int8)
    for a in (symbols, act, chip):
        a.setflags(write=False)
    return AliceProgram(scenario, symbols, act, chip)


def program_idle(protocol: Protocol) -> AliceProgram:                          # C0
    return make_program(protocol, "C0", np.full(protocol.n_frames, -1))


def program_constant(protocol: Protocol, symbol: int) -> AliceProgram:          # C1 (0), C2 (1)
    return make_program(protocol, "C1" if symbol == 0 else "C2", np.full(protocol.n_frames, symbol))


def program_switching(protocol: Protocol, pattern=(0, 0, 1, 1)) -> AliceProgram:   # C3
    return make_program(protocol, "C3", np.resize(np.asarray(pattern), protocol.n_frames))


def program_window(protocol: Protocol, symbol: int, start: int, stop: int) -> AliceProgram:   # C4
    """Symbol ``symbol`` applied in slots [start, stop), idle elsewhere (onset / offset)."""
    if not 0 <= start < stop <= protocol.n_slots:
        raise ValueError("need 0 <= start < stop <= n_slots")
    slots = np.arange(protocol.n_slots)
    active = (slots >= start) & (slots < stop)
    frames = np.full(protocol.n_frames, -1)
    frames[np.unique(slots[active] // protocol.frame_length)] = symbol
    return make_program(protocol, "C4", frames, active)


def program_random(protocol: Protocol, rng: np.random.Generator) -> AliceProgram:   # C5
    return make_program(protocol, "C5", rng.integers(0, 2, protocol.n_frames))


# --------------------------------------------------------------------------- physics
@dataclass(frozen=True)
class PhysicsConfig:
    model: str = "pair_stream"           # pair_stream | register
    source: str = "phi_plus"             # see operations.source_state
    alpha: float = np.pi / 4             # partial source: cos(alpha)|00> + sin(alpha)|11>
    werner_p: float = 0.0
    family: str = "projective"           # operations.ALICE_FAMILIES (or SENSITIVITY_FAMILIES)
    family_params: dict = field(default_factory=dict)
    sensitivity: bool = False            # True: the family acts on BOB's qubit (checker control only)
    order: str = "alice_first"           # alice_first | bob_first (within a slot)
    bob_eta: float = 1.0                 # Bob's measurement strength (1 = projective)
    refresh: int = 0                     # register: re-prepare the pair every `refresh` slots (0 = never)
    bob_schedule: str = "random"         # random (Bob's own stream) | cyclic | fixed:<basis>
    readout_flip: float = 0.0            # Bob's classical detector error

    def __post_init__(self) -> None:
        if self.model not in ("pair_stream", "register"):
            raise ValueError(f"unknown model {self.model!r}")
        if self.order not in ("alice_first", "bob_first"):
            raise ValueError(f"unknown order {self.order!r}")
        if self.model == "pair_stream" and self.bob_eta != 1.0:
            raise ValueError("pair_stream: every pair is measured once by Bob (projective, eta = 1)")
        if not 0.0 <= self.readout_flip < 0.5:
            raise ValueError("readout_flip must lie in [0, 0.5)")

    def describe(self) -> dict:
        return {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.__dict__.items()}


@dataclass(frozen=True, eq=False)
class HiddenRecord:
    program: AliceProgram
    instrument: np.ndarray            # int8 per slot (0 idle, 1 chip +1, 2 chip -1)
    alice_outcome: np.ndarray         # int8 per slot: +1 / -1, 0 = no outcome (unitary / channel / idle)
    config: dict
    series_id: str


@dataclass(frozen=True, eq=False)
class SeriesRecord:
    bob: BobView
    hidden: HiddenRecord


def bob_schedule(protocol: Protocol, cfg: PhysicsConfig, streams: RngStreams) -> np.ndarray:
    nb, n = len(protocol.bob_bases), protocol.n_slots
    if cfg.bob_schedule == "random":
        return streams.get("bob_basis").integers(0, nb, n).astype(np.uint8)
    if cfg.bob_schedule == "cyclic":
        return (np.arange(n) % nb).astype(np.uint8)
    if cfg.bob_schedule.startswith("fixed:"):
        return np.full(n, protocol.bob_bases.index(cfg.bob_schedule.split(":", 1)[1]), dtype=np.uint8)
    raise ValueError(f"unknown Bob schedule {cfg.bob_schedule!r}")


def _sample_index(p: np.ndarray, u: float) -> int:
    c = np.cumsum(p)
    return int(min(np.searchsorted(c / c[-1], u, side="right"), p.size - 1))


def _apply(superops: np.ndarray, v: np.ndarray, u: float) -> tuple[int, np.ndarray]:
    """One instrument on the vectorised state: sample its outcome with u, return the updated state."""
    branches = superops @ v
    p = np.maximum(branches[:, TRACE_INDEX].sum(axis=1).real, 0.0)
    k = 0 if p.size == 1 else _sample_index(p, u)
    w = branches[k] / branches[k, TRACE_INDEX].sum().real
    return k, w


def joint_table(rho0: np.ndarray, alice: tuple[Instrument, ...], bob: tuple[Instrument, ...]) -> np.ndarray:
    """P[j, beta, k, b] for one fresh pair: Alice instrument j (outcome k, padded to 2), Bob basis beta
    (outcome b: 0 <-> +1). Computed from the joint state; nothing is assumed about marginals."""
    v0 = np.asarray(rho0, dtype=complex).reshape(16)
    out = np.zeros((len(alice), len(bob), 2, 2))
    for j, a in enumerate(alice):
        for k, s_a in enumerate(a.superoperators()):
            w = s_a @ v0
            for beta, b in enumerate(bob):
                for bi, s_b in enumerate(b.superoperators()):
                    out[j, beta, k, bi] = (s_b @ w)[TRACE_INDEX].sum().real
    return np.maximum(out, 0.0)


def simulate(protocol: Protocol, program: AliceProgram, cfg: PhysicsConfig, streams: RngStreams,
             series_id: str = "series") -> SeriesRecord:
    rho0 = source_state(cfg.source, cfg.alpha, cfg.werner_p)
    alice = chip_instruments(cfg.family, cfg.family_params, sensitivity=cfg.sensitivity)
    bob = bob_measurements(protocol.bob_bases, cfg.bob_eta)
    n = protocol.n_slots
    basis = bob_schedule(protocol, cfg, streams)
    instr = program.instrument_index()
    ua = streams.get("alice_meas").random(n)          # always n draws: consumption independent of Alice
    ub = streams.get("bob_meas").random(n)
    if cfg.model == "pair_stream":
        a_out, b_idx = _pair_stream(rho0, alice, bob, instr, basis, ua, ub, cfg.order)
    else:
        a_out, b_idx = _register(rho0, alice, bob, instr, basis, ua, ub, cfg.order, cfg.refresh)
    b = np.where(b_idx == 0, 1, -1).astype(np.int8)
    flips = streams.get("detector_B").random(n) < cfg.readout_flip
    b = np.where(flips, -b, b).astype(np.int8)
    view = BobView(slot=np.arange(n), basis=basis, outcome=b, basis_catalog=protocol.bob_bases)
    single = np.array([a.n_outcomes == 1 for a in alice])
    a_pm = np.where(single[instr], 0, np.where(a_out == 0, 1, -1)).astype(np.int8)
    hidden = HiddenRecord(program, instr, a_pm, cfg.describe(), series_id)
    return SeriesRecord(view, hidden)


def _pair_stream(rho0, alice, bob, instr, basis, ua, ub, order):
    table = joint_table(rho0, alice, bob)[instr, basis]           # (n, k, b)
    if order == "alice_first":
        p_k = table.sum(axis=2)
        k = (ua >= p_k[:, 0] / p_k.sum(axis=1)).astype(np.int8)
        rows = np.arange(len(k))
        p_b = table[rows, k]
        b = (ub >= p_b[:, 0] / p_b.sum(axis=1)).astype(np.int8)
    else:
        p_b = table.sum(axis=1)
        b = (ub >= p_b[:, 0] / p_b.sum(axis=1)).astype(np.int8)
        rows = np.arange(len(b))
        p_k = table[rows, :, b]
        k = (ua >= p_k[:, 0] / np.maximum(p_k.sum(axis=1), 1e-300)).astype(np.int8)
    return k, b


def _register(rho0, alice, bob, instr, basis, ua, ub, order, refresh):
    s_alice = [a.superoperators() for a in alice]
    s_bob = [b.superoperators() for b in bob]
    v0 = np.asarray(rho0, dtype=complex).reshape(16)
    v = v0.copy()
    n = len(instr)
    a_out = np.zeros(n, dtype=np.int8)
    b_out = np.zeros(n, dtype=np.int8)
    for t in range(n):
        if refresh and t and t % refresh == 0:
            v = v0.copy()
        if order == "alice_first":
            a_out[t], v = _apply(s_alice[instr[t]], v, ua[t])
            b_out[t], v = _apply(s_bob[basis[t]], v, ub[t])
        else:
            b_out[t], v = _apply(s_bob[basis[t]], v, ub[t])
            a_out[t], v = _apply(s_alice[instr[t]], v, ua[t])
        if t % 64 == 63:                                   # keep the state Hermitian against rounding
            m = v.reshape(4, 4)
            v = (0.5 * (m + m.conj().T)).reshape(16)
    return a_out, b_out
