"""Interface of a physical model (standard QM now; alternative models in stage S4).

A model maps a Scenario to the exact outcome tree at requested times (``branches``). Everything
Bob can observe and everything visible only by comparing the parties' records is computed from
that tree by ``qhkc_sim.analysis`` -- the same analyser for every model, so a model cannot
"report" a signal: it can only produce states and outcome laws.

Each model declares:
* ``premises``  -- the physical assumptions it adds or changes (standard QM declares its own);
* ``linear``    -- whether the state update is linear in the density matrix (no-signalling
                   theorems need linearity + tensor-product locality + Born rule);
* ``references``-- where the equations come from;
* ``channels``  -- every mechanism of the model (beyond the scenario's own dynamics) by which one
                   party's choice can reach another party's results (``categories.Channel``);
                   empty for models that add none. ``category`` follows from it (audit 2026-12).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from ..evolution import Branch, Scenario


class PhysicalModel(ABC):
    name: str = "model"
    premises: tuple[str, ...] = ()
    linear: bool = True
    references: tuple[str, ...] = ()
    channels: tuple = ()

    @property
    def category(self) -> int:
        from ..categories import category_of

        return category_of(self.channels)

    @abstractmethod
    def branches(self, scenario: Scenario, times: Sequence[float], *, max_step: float = 1e-2) -> list[list[Branch]]:
        """Outcome tree (probabilities, conditional states) at every requested time."""

    def describe(self) -> dict:
        return {"name": self.name, "linear": self.linear, "premises": list(self.premises),
                "references": list(self.references), "category": self.category,
                "channels": [c.describe() for c in self.channels]}
