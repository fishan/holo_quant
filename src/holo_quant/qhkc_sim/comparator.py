"""ModelComparator: the same scenarios and the same Bell tests across physical models.

Two levels of comparison, both computed by the same code for every model:

* states   -- models that produce outcome trees (standard QM, collapse, nonlinear QM) run the same
              Scenario and action set through ``analysis.AliceBobStudy``; what differs between models
              is only the tree they return;
* boxes    -- every model, including those without a state space (GPT boxes, hidden variables),
              is reduced to its behaviour p(a, b | x, y) on the CHSH settings; no-signalling in both
              directions, CHSH and membership of the local polytope are then properties of the box.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .analysis import AliceBobStudy
from .evolution import Scenario
from .interaction import Protocol
from .measurement import pauli_measurement
from .models.base import PhysicalModel
from .models.gpt import Box
from .sampling import joint_law


def compare_states(scenario: Scenario, actions: Mapping[str, Protocol], reference: str, times: Sequence[float],
                   models: Mapping[str, PhysicalModel], **kw) -> dict:
    out = {}
    for key, model in models.items():
        res = AliceBobStudy(scenario, actions, reference=reference, times=times, model=model, **kw).analyze()
        out[key] = {"model": model.describe(), "category": res.get("category"), "holevo_max": max(res["holevo_over_actions"]),
                    "actions": {n: {"category": a["classification"]["category"],
                                    "max": {k: a["classification"]["max"][k]
                                            for k in ("d_ab", "d_bob", "observer_tv_max", "record_info", "d_chsh")}}
                                for n, a in res["actions"].items()}}
    return out


def scenario_box(model: PhysicalModel, scenario: Scenario, alice_axes, bob_axes, t_alice: float, t_bob: float, *,
                 alice: str = "A", bob: str = "B", max_step: float = 1e-2, name: str | None = None) -> Box:
    """p(a, b | x, y): Alice measures axis x at t_alice, Bob axis y at t_bob, in the model's dynamics."""
    p = np.zeros((2, 2, 2, 2))
    a_subs = next(pr.subsystems for pr in scenario.protocols if pr.party == alice)
    b_subs = next(pr.subsystems for pr in scenario.protocols if pr.party == bob)
    for x, ax in enumerate(alice_axes):
        for y, by in enumerate(bob_axes):
            sc = scenario.with_protocol(Protocol(alice, a_subs, operations=[(t_alice, pauli_measurement(ax), alice, "a")]))
            sc = sc.with_protocol(Protocol(bob, b_subs, operations=[(t_bob, pauli_measurement(by), bob, "b")]))
            tree = model.branches(sc, [0.0, max(t_alice, t_bob)], max_step=max_step)[-1]
            keys, probs = joint_law(tree, [alice, bob])
            for (ra, rb), q in zip(keys, probs):
                p[ra[0], rb[0], x, y] += q
    chans = tuple(model.channels) + tuple(scenario.channels())        # model + scenario channels (audit 2026-12)
    return Box(p, name or model.name, tuple(model.premises), chans)


def compare_boxes(boxes: Mapping[str, tuple[Box, float]]) -> dict:
    """{name: (box, Monte Carlo SE of its entries or 0)} -> table of CHSH / signalling / locality."""
    out = {}
    for key, (box, se) in boxes.items():
        d = box.describe()
        d["mc_se_entry"] = se
        d["signalling_a_to_b_beyond_noise"] = d["signalling_a_to_b"] > max(1e-9, 6 * se)
        out[key] = d
    return out
