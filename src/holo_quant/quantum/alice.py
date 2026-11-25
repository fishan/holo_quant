"""Alice's laboratory: local unitaries and measurements on qubit A (index 0) ONLY.

Every operation has the form (U_A (x) I_B) rho (U_A (x) I_B)^dagger or a projector
Pi_a (x) I_B; nothing here ever touches Bob's qubit directly.
"""
from __future__ import annotations

from typing import Union

import numpy as np

from ..rng import RngStreams
from .bases import MeasurementBasis
from .detectors import DetectorModel
from .gates import UnitarySpec
from .linalg import CDTYPE, I2, embed, expectation, partial_trace, trace
from .sampling import normalize_probabilities, sample_binary
from .state import QuantumState

AliceAction = Union[UnitarySpec, str, np.ndarray]


class AliceStation:
    QUBIT = 0

    def __init__(self, streams: RngStreams | None = None, detector: DetectorModel | None = None) -> None:
        self._streams = streams
        self.detector = detector or DetectorModel()

    # ------------------------------------------------------------------ physics (stateless)
    @staticmethod
    def unitary_matrix(action: AliceAction) -> np.ndarray:
        if isinstance(action, UnitarySpec):
            return action.matrix()
        if isinstance(action, str):
            return UnitarySpec(action).matrix()
        u = np.asarray(action, dtype=CDTYPE)
        if u.shape[-2:] != (2, 2):
            raise ValueError("Alice's operations act on her single qubit: expected a (2, 2) matrix")
        return u

    @classmethod
    def apply(cls, state: QuantumState, action: AliceAction) -> QuantumState:
        return state.apply_local_unitary(cls.unitary_matrix(action), cls.QUBIT)

    @classmethod
    def outcome_probabilities(cls, state: QuantumState, basis: MeasurementBasis) -> np.ndarray:
        """p(a) = Tr[(Pi_a (x) I) rho], shape (..., 2)."""
        p = np.stack([expectation(state.rho, embed(proj, cls.QUBIT)) for proj in basis.projectors()], axis=-1)
        return normalize_probabilities(p)

    @classmethod
    def conditional_bob_states(cls, state: QuantumState, basis: MeasurementBasis) -> tuple[np.ndarray, np.ndarray]:
        """Lueders rule: p(a) and Bob's collapsed state rho_B|a = Tr_A[P_a rho P_a] / p(a).

        Returns p_a with shape (..., 2) and rho_b_given_a with shape (..., 2, 2, 2) = [..., a, i, j].
        Impossible outcomes (p(a) = 0) get I/2 as a placeholder; they are never sampled.
        """
        probs, states = [], []
        for proj in basis.projectors():
            p4 = embed(proj, cls.QUBIT)
            unnorm = p4 @ state.rho @ p4
            pa = np.real(trace(unnorm))
            rb = partial_trace(unnorm, keep=1)
            safe = np.where(pa > 1e-15, pa, 1.0)[..., None, None]
            rb = np.where((pa > 1e-15)[..., None, None], rb / safe, I2 / 2.0)
            probs.append(pa)
            states.append(rb)
        return normalize_probabilities(np.stack(probs, axis=-1)), np.stack(states, axis=-3)

    @classmethod
    def measure_nonselective(cls, state: QuantumState, basis: MeasurementBasis) -> QuantumState:
        """State after Alice measures but the outcome is not known to anybody."""
        out = None
        for proj in basis.projectors():
            p4 = embed(proj, cls.QUBIT)
            term = p4 @ state.rho @ p4
            out = term if out is None else out + term
        return QuantumState(out, validate=False)

    # ------------------------------------------------------------------ sampling (Alice's streams only)
    def _rng(self, name: str) -> np.random.Generator:
        if self._streams is None:
            raise RuntimeError("AliceStation needs RngStreams to sample outcomes")
        return self._streams.get(name)

    def sample(self, probs: np.ndarray) -> np.ndarray:
        """One Born-rule draw per event from Alice's own stream ('alice_meas')."""
        probs = normalize_probabilities(probs)
        u = self._rng("alice_meas").random(probs.shape[0])
        return sample_binary(probs, u)

    def detect(self, true_outcomes: np.ndarray) -> np.ndarray:
        n = len(true_outcomes)
        u_flip = self._rng("detector_A").random(n)
        u_loss = self._rng("loss_A").random(n)
        return self.detector.apply(true_outcomes, u_flip, u_loss)
