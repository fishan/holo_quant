"""Bob's laboratory.

Bob's Born rule accepts ONLY his single-qubit (2 x 2) reduced density matrix. The only access
to the pair is ``reduced_state`` (a partial trace over Alice). This module deliberately imports
nothing from Alice's station, the ground-truth schemas or the experiment layer; a test checks it.
"""
from __future__ import annotations

import numpy as np

from ..rng import RngStreams
from .bases import MeasurementBasis
from .detectors import DetectorModel
from .sampling import normalize_probabilities, sample_binary
from .state import QuantumState


class BobStation:
    QUBIT = 1

    def __init__(self, streams: RngStreams | None = None, detector: DetectorModel | None = None) -> None:
        self._streams = streams
        self.detector = detector or DetectorModel()

    @classmethod
    def reduced_state(cls, state: QuantumState) -> np.ndarray:
        """rho_B = Tr_A(rho_AB)."""
        return state.reduced(keep=cls.QUBIT)

    @staticmethod
    def outcome_probabilities(rho_b: np.ndarray, basis: MeasurementBasis) -> np.ndarray:
        """P(b) = Tr(Pi_b rho_B) for a (..., 2, 2) single-qubit state; returns (..., 2)."""
        rho_b = np.asarray(rho_b)
        if rho_b.ndim < 2 or rho_b.shape[-2:] != (2, 2):
            raise TypeError(
                "BobStation accepts only Bob's single-qubit (..., 2, 2) reduced state, "
                f"got shape {rho_b.shape}"
            )
        proj = basis.projector_stack()  # (2, 2, 2)
        p = np.real(np.einsum("bij,...ji->...b", proj, rho_b))
        return normalize_probabilities(p)

    # ------------------------------------------------------------------ sampling (Bob's streams only)
    def _rng(self, name: str) -> np.random.Generator:
        if self._streams is None:
            raise RuntimeError("BobStation needs RngStreams to sample outcomes")
        return self._streams.get(name)

    def sample(self, probs: np.ndarray) -> np.ndarray:
        """One Born-rule draw per event from Bob's own stream ('bob_meas')."""
        probs = normalize_probabilities(probs)
        u = self._rng("bob_meas").random(probs.shape[0])
        return sample_binary(probs, u)

    def detect(self, true_outcomes: np.ndarray) -> np.ndarray:
        n = len(true_outcomes)
        u_flip = self._rng("detector_B").random(n)
        u_loss = self._rng("loss_B").random(n)
        return self.detector.apply(true_outcomes, u_flip, u_loss)
