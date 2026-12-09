"""Standard quantum mechanics of open systems: the reference model."""
from __future__ import annotations

from typing import Sequence

from ..evolution import Branch, Scenario, history_trajectory
from .base import PhysicalModel


class StandardQM(PhysicalModel):
    name = "standard_qm"
    linear = True
    premises = (
        "states are density matrices on a tensor product of the parties' and environments' spaces",
        "between events: GKSL (Lindblad) evolution of the whole space, non-Markovian effects only "
        "through explicitly modelled environment modes",
        "events: quantum instruments (Kraus operators per outcome); Born rule p_k = Tr[K rho K^+]; "
        "Lueders-type update rho -> K rho K^+ / p_k",
        "a party acts only on its own subsystems; any interaction between parties is an explicit, "
        "flagged Hamiltonian term or shared environment",
    )
    references = (
        "Nielsen & Chuang 2010, ch. 2, 8",
        "Gorini, Kossakowski & Sudarshan 1976; Lindblad 1976",
        "Davies & Lewis 1970 (instruments)",
    )

    def branches(self, scenario: Scenario, times: Sequence[float], *, max_step: float = 1e-2) -> list[list[Branch]]:
        return history_trajectory(scenario, times, max_step=max_step)
