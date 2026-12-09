"""Communication channels between parties and the three categories of experiments (audit, 2026-12).

The research question is whether information about Alice's action can become available to Bob
ONLY through the physical system of entangled particles, with no additional channel. Every model
and every scenario is therefore assigned to exactly one category:

    ENTANGLEMENT_ONLY      (1) the parties act only on their own subsystems; no term of the dynamics
                               connects them, and the model contains no mechanism that carries
                               Alice's choice to Bob. The ONLY category that answers the question.
    PHYSICAL_INTERACTION   (2) entanglement plus an additional physical interaction between the
                               parties' subsystems (coupling Hamiltonian, shared environment mode,
                               any multi-subsystem term connecting them). Legitimate physics, but a
                               signal here travels through the interaction, not through entanglement.
    EXPLICIT_CHANNEL       (3) a model with an explicitly postulated communication mechanism: a
                               classical bit sent from Alice to Bob, a box whose definition makes
                               Bob's output depend on Alice's setting, or a rule that lets Bob's
                               dynamics read the state prepared by Alice's measurement (remote
                               state reduction feeding a nonlinear law). Controls -- never evidence
                               of transmission through entanglement.

A ``Channel`` records the nature, direction, mechanism and source location of one such mechanism.
Scenario-level channels (category 2) are found from the dynamics itself by
``Scenario.party_connections`` (connectivity of all multi-subsystem terms), not from labels.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

ENTANGLEMENT_ONLY = 1
PHYSICAL_INTERACTION = 2
EXPLICIT_CHANNEL = 3

NAMES = {
    ENTANGLEMENT_ONLY: "1: entanglement only, no additional channel",
    PHYSICAL_INTERACTION: "2: entanglement + additional physical interaction",
    EXPLICIT_CHANNEL: "3: explicit (postulated) communication channel -- control model",
}
NAMES_RU = {
    ENTANGLEMENT_ONLY: "1: только запутанность, без дополнительного канала",
    PHYSICAL_INTERACTION: "2: запутанность + дополнительное физическое взаимодействие",
    EXPLICIT_CHANNEL: "3: явно заданный канал связи (контрольная модель)",
}


@dataclass(frozen=True)
class Channel:
    kind: str            # e.g. "classical_bit", "remote_state_reduction", "coupling_hamiltonian"
    direction: str       # "A->B", "B->A", "A<->B"
    mechanism: str       # what is transmitted and how
    where: str           # module:function (source location)
    category: int        # PHYSICAL_INTERACTION or EXPLICIT_CHANNEL

    def describe(self) -> dict:
        return asdict(self)


def category_of(channels: Iterable[Channel]) -> int:
    """Category of a model/scenario from its channels: the highest one present (3 > 2 > 1)."""
    return max((c.category for c in channels), default=ENTANGLEMENT_ONLY)
