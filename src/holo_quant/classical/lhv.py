"""Local-hidden-variable (LHV) pair sources: classical controls for experiment D.

Both models implement the same ``PairSource`` interface as the quantum engines, so the whole
pipeline (storage, analysis, later encoding/HoloCube) runs on them unchanged.

* ``InstructionSetLHV`` — every pair carries three hidden bits (lambda_X, lambda_Y, lambda_Z):
  a pre-written answer for each Pauli axis. It reproduces the quantum statistics of a Bell
  state EXACTLY as long as both sides only measure along Pauli axes X / Y / Z.
* ``BlochVectorLHV`` — Bell's 1964 model: a hidden unit vector lambda, outcome = sign(n . lambda).
  Works for any direction; E(theta) = 1 - 2 theta / pi instead of cos(theta), so CHSH <= 2.

Each party's outcome depends only on the shared lambda (created at the source) and on that
party's own setting, i.e. the model is local and non-signalling by construction.
Alice's local unitary U is modelled as a rotation of her measurement direction:
measuring n after U equals measuring R(U)^T n.
"""
from __future__ import annotations

import numpy as np

from ..config import NoiseConfig
from ..data.schemas import NO_CLICK
from ..quantum.alice import AliceStation
from ..quantum.bob import BobStation
from ..quantum.detectors import DetectorModel
from ..quantum.engine import assemble_batch
from ..quantum.linalg import correlation_tensor, so3_from_su2
from ..quantum.schedule import Schedule
from ..quantum.sources import BellSource
from ..rng import RngStreams


class _LHVBase:
    name = "lhv"
    synthetic_leak = False

    def __init__(self, state_type: str = "PHI_PLUS", noise: NoiseConfig | None = None) -> None:
        self.noise = noise or NoiseConfig()
        if self.noise.has_quantum_noise:
            raise ValueError("LHV sources support only classical detector noise (detector_flip, loss)")
        self.state_type = state_type.upper()
        # Correlation tensor of the quantum state that the classical model imitates.
        self.target_tensor = correlation_tensor(BellSource(self.state_type).create_pair().rho)

    @staticmethod
    def effective_alice_directions(schedule: Schedule) -> list[np.ndarray | None]:
        """Per condition: Alice's measurement direction after her unitary, R(U)^T n (None: no measurement)."""
        out: list[np.ndarray | None] = []
        for c in schedule.conditions:
            if c.basis is None:
                out.append(None)
            else:
                out.append(so3_from_su2(c.unitary.matrix()).T @ c.basis.vector)
        return out

    def _values(self, hidden: np.ndarray, direction: np.ndarray, side: str) -> np.ndarray:
        raise NotImplementedError

    def _hidden(self, streams: RngStreams, n: int) -> np.ndarray:
        raise NotImplementedError

    def generate(self, schedule: Schedule, streams: RngStreams, series_id: str = "series"):
        n = len(schedule)
        hidden = self._hidden(streams, n)
        a_true = np.full(n, NO_CLICK, dtype=np.int8)
        for ci, direction in enumerate(self.effective_alice_directions(schedule)):
            mask = schedule.label == ci
            if direction is not None and mask.any():
                a_true[mask] = (self._values(hidden[mask], direction, "alice") < 0).astype(np.int8)
        b_true = np.empty(n, dtype=np.int8)
        for bi, basis in enumerate(schedule.bob_bases):
            mask = schedule.bob_basis == bi
            if mask.any():
                b_true[mask] = (self._values(hidden[mask], basis.vector, "bob") < 0).astype(np.int8)
        alice = AliceStation(streams, DetectorModel.from_side_noise(self.noise.alice))
        bob = BobStation(streams, DetectorModel.from_side_noise(self.noise.bob))
        b_obs = bob.detect(b_true)
        a_obs = alice.detect(a_true)
        measured = a_true >= 0
        p_bob = np.stack([b_true == 0, b_true == 1], axis=1).astype(float)
        p_alice = np.where(measured[:, None], np.stack([a_true == 0, a_true == 1], axis=1), np.nan)
        diagnostics = {
            "p_bob": p_bob,  # conditional on lambda: deterministic
            "p_alice": p_alice,
            "p_joint": np.full((n, 2, 2), np.nan),
            "p_bob_given_alice": np.full((n, 2, 2), np.nan),
            "rho_b": np.full((n, 2, 2), np.nan, dtype=np.complex128),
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


class InstructionSetLHV(_LHVBase):
    name = "lhv_instruction_set"

    def __init__(self, state_type: str = "PHI_PLUS", noise: NoiseConfig | None = None) -> None:
        super().__init__(state_type, noise)
        t = self.target_tensor
        if not np.allclose(t, np.diag(np.diag(t)), atol=1e-12):
            raise ValueError("InstructionSetLHV needs a diagonal correlation tensor (Bell states)")
        self.axis_signs = np.sign(np.diag(t))

    def _hidden(self, streams, n):
        return streams.get("hidden_lambda").integers(0, 2, size=(n, 3)).astype(np.int8)

    @staticmethod
    def pauli_axis(direction: np.ndarray) -> tuple[int, float]:
        d = np.asarray(direction, dtype=float)
        k = int(np.argmax(np.abs(d)))
        if abs(abs(d[k]) - 1.0) > 1e-9:
            raise ValueError(f"InstructionSetLHV supports only Pauli-axis measurements, got direction {d}")
        return k, float(np.sign(d[k]))

    def _values(self, hidden, direction, side):
        k, s = self.pauli_axis(direction)
        v = 1.0 - 2.0 * hidden[:, k]           # Alice's pre-written answer along axis k
        if side == "bob":
            v = v * self.axis_signs[k]          # reproduce the target correlation sign
        return s * v


class BlochVectorLHV(_LHVBase):
    name = "lhv_bloch_vector"

    def __init__(self, state_type: str = "PHI_PLUS", noise: NoiseConfig | None = None) -> None:
        super().__init__(state_type, noise)
        t = self.target_tensor
        if not np.allclose(t.T @ t, np.eye(3), atol=1e-12):
            raise ValueError("BlochVectorLHV needs an orthogonal correlation tensor (Bell states)")

    def _hidden(self, streams, n):
        lam = streams.get("hidden_lambda").standard_normal((n, 3))
        return lam / np.linalg.norm(lam, axis=1, keepdims=True)

    def _values(self, hidden, direction, side):
        d = np.asarray(direction, dtype=float)
        if side == "bob":
            d = self.target_tensor @ d
        proj = hidden @ d
        return np.where(proj >= 0, 1.0, -1.0)

    def expected_correlation(self, alice_direction: np.ndarray, bob_direction: np.ndarray) -> float:
        """E = 1 - 2 angle(a, T b) / pi."""
        a = np.asarray(alice_direction, dtype=float)
        b = self.target_tensor @ np.asarray(bob_direction, dtype=float)
        cos = float(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))
        return 1.0 - 2.0 * np.arccos(cos) / np.pi
