"""Exact probability calculus of the standard model: no-signalling checked, not assumed.

``sequence_law`` enumerates EVERY history of a short series (all outcomes of Alice's instruments
and of Bob's measurements, in time order, with the Kraus update after each event) and returns the
exact probability of each history. Bob's law is then obtained numerically by summing over Alice's
outcomes. Comparing Bob's law under different Alice programs (idle / K0 / K1) is the exact
no-signalling control of the standard model, including sequential operations and back-action.
The joint law (Alice's outcomes + Bob's) does depend on the program: the key is imprinted in the
correlations, which Bob cannot evaluate without Alice's data.
"""
from __future__ import annotations

import itertools

import numpy as np

from ..quantum.linalg import partial_trace
from .model import TRACE_INDEX, PhysicsConfig, make_program
from .operations import Instrument, bob_measurements, chip_instruments, projective, source_state
from .view import Protocol


def sequence_law(rho0: np.ndarray, alice_steps: list[Instrument], bob_steps: list[Instrument], *,
                 order: str = "alice_first", refresh: int = 0,
                 alice_readout: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(probabilities, Alice labels, Bob labels) of all histories. Labels: outcome index, -1 = none.

    ``alice_readout``: Alice additionally measures her qubit in this basis right after her instrument
    in every slot (two-party analysis only; it is part of Alice's actions, hidden from Bob)."""
    v0 = np.asarray(rho0, dtype=complex).reshape(1, 16)
    states, a_lab, b_lab = v0.copy(), np.zeros((1, 0), int), np.zeros((1, 0), int)
    readout = None if alice_readout is None else projective("readout", alice_readout).superoperators()

    def expand(states, labels, superops, record):
        n_out = superops.shape[0]
        new = np.einsum("kij,mj->mki", superops, states).reshape(-1, 16)
        rep = np.repeat(labels, n_out, axis=0)
        lab = np.tile(np.arange(n_out), states.shape[0]) if (record and n_out > 1) else np.full(rep.shape[0], -1)
        return new, np.concatenate([rep, lab[:, None]], axis=1)

    for t, (a, b) in enumerate(zip(alice_steps, bob_steps)):
        if refresh and t and t % refresh == 0:
            w = states[:, TRACE_INDEX].sum(axis=1)
            states = w[:, None] * v0
        events = [("a", a), ("b", b)] if order == "alice_first" else [("b", b), ("a", a)]
        for who, ins in events:
            if who == "a":
                states, a_lab = expand(states, a_lab, ins.superoperators(), True)
                b_lab = np.repeat(b_lab, ins.n_outcomes, axis=0)
                if readout is not None:
                    states, a_lab = expand(states, a_lab, readout, True)
                    b_lab = np.repeat(b_lab, 2, axis=0)
            else:
                states, b_lab = expand(states, b_lab, ins.superoperators(), True)
                a_lab = np.repeat(a_lab, ins.n_outcomes, axis=0)
    probs = states[:, TRACE_INDEX].sum(axis=1).real
    return probs, a_lab, b_lab


def marginal(probs: np.ndarray, labels: np.ndarray) -> dict[tuple, float]:
    out: dict[tuple, float] = {}
    for p, row in zip(probs, map(tuple, labels)):
        out[row] = out.get(row, 0.0) + float(p)
    return out


def total_variation(p: dict, q: dict) -> float:
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def bob_marginal_invariance(rho0: np.ndarray, instruments) -> float:
    """max |rho_B(after Alice's non-selective instrument) - rho_B(before)| over the instruments."""
    v0 = np.asarray(rho0, dtype=complex).reshape(16)
    rb0 = partial_trace(np.asarray(rho0), keep=1)
    return max(float(np.max(np.abs(partial_trace((ins.channel_superoperator() @ v0).reshape(4, 4), keep=1) - rb0)))
               for ins in instruments)


def no_signalling_check(cfg: PhysicsConfig, protocol: Protocol, n_steps: int = 6) -> dict:
    """Exact Bob laws of the first ``n_steps`` slots under C0 (idle), C1 (K0), C2 (K1) and the two
    constant-chip programs (every slot chip +1 / chip -1), so that every instrument meets every one
    of Bob's bases whatever the first chips of the keys are."""
    rho0 = source_state(cfg.source, cfg.alpha, cfg.werner_p)
    instruments = chip_instruments(cfg.family, cfg.family_params, sensitivity=cfg.sensitivity)
    bob = bob_measurements(protocol.bob_bases, cfg.bob_eta)
    basis_seq = [bob[t % len(bob)] for t in range(n_steps)]          # all of Bob's bases appear
    refresh = 1 if cfg.model == "pair_stream" else cfg.refresh
    programs = {name: make_program(protocol, name, symbols).instrument_index()[:n_steps]
                for name, symbols in (("C0", np.full(protocol.n_frames, -1)), ("C1", np.zeros(protocol.n_frames)),
                                      ("C2", np.ones(protocol.n_frames)))}
    programs["chip+"], programs["chip-"] = np.ones(n_steps, int), np.full(n_steps, 2)
    laws_b, laws_j = {}, {}
    measuring = any(ins.n_outcomes > 1 for ins in instruments[1:])
    for name, idx in programs.items():
        steps = [instruments[i] for i in idx]
        probs, a_lab, b_lab = sequence_law(rho0, steps, basis_seq, order=cfg.order, refresh=refresh)
        laws_b[name] = marginal(probs, b_lab)
        laws_j[name] = []
        for readout in ((None,) if measuring else ("X", "Y", "Z")):
            pr, al, bl = sequence_law(rho0, steps, basis_seq, order=cfg.order, refresh=refresh, alice_readout=readout)
            laws_j[name].append(marginal(pr, np.concatenate([al, bl], axis=1)))
    bob_tv = max(total_variation(laws_b[x], laws_b[y]) for x, y in itertools.combinations(laws_b, 2))
    joint_tv = max(total_variation(p, q) for p, q in zip(laws_j["C1"], laws_j["C2"]))
    joint_chip = max(total_variation(p, q) for p, q in zip(laws_j["chip+"], laws_j["chip-"]))
    return {"n_steps": n_steps, "programs": list(programs), "histories": int(sum(len(v) for v in laws_b.values())),
            "bob_law_max_tv": float(bob_tv), "joint_law_tv_K0_vs_K1": float(joint_tv),
            "joint_law_tv_chip_plus_vs_minus": float(joint_chip),
            "bob_marginal_max_shift": bob_marginal_invariance(rho0, instruments),
            "probability_total": float(sum(laws_b["C1"].values()))}
