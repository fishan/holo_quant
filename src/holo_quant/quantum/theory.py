"""Exact quantum predictions, including noise, used as the reference for validation.

Per-pair random phase noise is replaced by its ensemble average (a dephasing channel); for
single-shot measurements of independent pairs this is exactly equivalent in distribution.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..config import NoiseConfig
from .alice import AliceStation
from .bases import MeasurementBasis
from .bob import BobStation
from .channels import side_channel
from .schedule import AliceCondition
from .sources import BellSource
from .state import QuantumState


def flip_matrix(f: float) -> np.ndarray:
    return np.array([[1.0 - f, f], [f, 1.0 - f]])


def noisy_pair_state(source: BellSource, noise: NoiseConfig) -> QuantumState:
    state = source.create_pair()
    ka = side_channel(noise.alice, average_phase_noise=True)
    kb = side_channel(noise.bob, average_phase_noise=True)
    if ka is not None:
        state = state.apply_local_channel(ka, 0)
    if kb is not None:
        state = state.apply_local_channel(kb, 1)
    return state.validate()


def state_after_condition(source: BellSource, noise: NoiseConfig, condition: AliceCondition) -> QuantumState:
    return AliceStation.apply(noisy_pair_state(source, noise), condition.unitary)


def reference_bob_state(source: BellSource, noise: NoiseConfig) -> np.ndarray:
    """Bob's reduced state when Alice does nothing."""
    return BobStation.reduced_state(noisy_pair_state(source, noise))


def bob_born_probabilities(source, noise, condition: AliceCondition, bob_basis: MeasurementBasis) -> np.ndarray:
    """Bob's marginal P(b) before detector effects (Alice's outcome unknown)."""
    state = state_after_condition(source, noise, condition)
    return BobStation.outcome_probabilities(BobStation.reduced_state(state), bob_basis)


def bob_observed_probabilities(source, noise, condition, bob_basis) -> np.ndarray:
    """[P(0), P(1), P(no click)] as seen by Bob, including readout flips and loss."""
    p = bob_born_probabilities(source, noise, condition, bob_basis) @ flip_matrix(noise.bob.detector_flip)
    loss = noise.bob.loss
    return np.array([(1.0 - loss) * p[0], (1.0 - loss) * p[1], loss])


def joint_observed_probabilities(source, noise, condition: AliceCondition, bob_basis) -> np.ndarray:
    """P(a, b) among coincidences (both detectors clicked), including readout flips."""
    if condition.basis is None:
        raise ValueError("joint probabilities require Alice to measure")
    state = state_after_condition(source, noise, condition)
    p = state.joint_probabilities(condition.basis, bob_basis)
    return flip_matrix(noise.alice.detector_flip).T @ p @ flip_matrix(noise.bob.detector_flip)


def correlation(source, noise, condition: AliceCondition, bob_basis) -> float:
    p = joint_observed_probabilities(source, noise, condition, bob_basis)
    return float(p[0, 0] + p[1, 1] - p[0, 1] - p[1, 0])


def conditional_bob_p0(source, noise, condition: AliceCondition, bob_basis) -> np.ndarray:
    """P(b = 0 | a) for a = 0, 1 among coincidences."""
    p = joint_observed_probabilities(source, noise, condition, bob_basis)
    return p[:, 0] / p.sum(axis=1)


def chsh_value(
    source,
    noise,
    alice_conditions: Sequence[AliceCondition],
    bob_bases: Sequence[MeasurementBasis],
) -> float:
    """S = E(a0,b0) + E(a0,b1) + E(a1,b0) - E(a1,b1)."""
    (a0, a1), (b0, b1) = alice_conditions, bob_bases
    return (
        correlation(source, noise, a0, b0)
        + correlation(source, noise, a0, b1)
        + correlation(source, noise, a1, b0)
        - correlation(source, noise, a1, b1)
    )


def steering_ensemble(source, noise, alice_basis: MeasurementBasis, unitary=None) -> dict:
    """Alice measures ``alice_basis``: p(a), Bob's conditional states, and their average."""
    state = noisy_pair_state(source, noise)
    if unitary is not None:
        state = AliceStation.apply(state, unitary)
    p_a, rho_cond = AliceStation.conditional_bob_states(state, alice_basis)
    average = np.einsum("a,aij->ij", p_a, rho_cond)
    return {"p_a": p_a, "rho_b_given_a": rho_cond, "average": average}


def chsh_settings() -> tuple[tuple[AliceCondition, AliceCondition], tuple[MeasurementBasis, MeasurementBasis]]:
    """Optimal CHSH settings for PHI_PLUS: Alice XZ(+pi/4), XZ(-pi/4); Bob Z, X -> S = 2 sqrt2."""
    a0 = AliceCondition("CHSH_A0", basis=MeasurementBasis.xz(np.pi / 4, "XZ(+pi/4)"))
    a1 = AliceCondition("CHSH_A1", basis=MeasurementBasis.xz(-np.pi / 4, "XZ(-pi/4)"))
    return (a0, a1), (MeasurementBasis.preset("Z"), MeasurementBasis.preset("X"))
