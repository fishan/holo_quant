"""AxisMix: a layer derived from the owner's AxisManifold (OAxis_v12) for this task, by permission of the owner (2026-12-25).

Half of the units have one axis (no routers), half have three axes with two routers: in trials on development data of stage E the first kind found
triple correlations, the second pair correlations. The threshold curve uses three numbers per unit ("scalar" mode of v12) and a trainable scale.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Axis(nn.Module):
    def __init__(self, d: int, units: int, axes: int):
        super().__init__()
        b = 1 / math.sqrt(d)
        self.n = nn.Parameter(torch.empty(axes, units, d).uniform_(-b, b))
        self.r = nn.Parameter(torch.empty(axes - 1, units, d).uniform_(-0.2 * b, 0.2 * b))
        self.r0 = nn.Parameter(torch.zeros(axes - 1, units))
        self.curve = nn.Parameter(torch.empty(3, units).uniform_(-0.1, 0.1))
        self.position = nn.Parameter(torch.stack([torch.randn(units), torch.zeros(units)]))
        self.scale = nn.Parameter(torch.zeros(units))

    def forward(self, x):
        axes = []
        for v in self.n:
            for a in axes:
                v = v - (v * a).sum(-1, keepdim=True) * a
            axes.append(F.normalize(v, dim=-1))
        s = F.linear(x, axes[0])
        for a, w, b in zip(axes[1:], self.r, self.r0):                       # turn towards the next axis by an angle chosen by the input
            theta = math.pi * torch.tanh(F.linear(x, w, b))
            s = s * torch.cos(theta) + F.linear(x, a) * torch.sin(theta)
        s = s * torch.exp(self.scale)
        t = torch.sigmoid(self.position[0] * s + self.position[1])
        c = self.curve
        return torch.tanh(s - ((1 - t) ** 2 * c[0] + 2 * t * (1 - t) * c[1] + t ** 2 * c[2]))


class AxisMix(nn.Module):
    def __init__(self, d: int, units: int):
        super().__init__()
        self.one, self.three, self.out = Axis(d, units // 2, 1), Axis(d, units - units // 2, 3), nn.Linear(units, 1)
        nn.init.zeros_(self.out.weight)

    def forward(self, x):
        return self.out(torch.cat([self.one(x), self.three(x)], -1))[:, 0]


def fit_predict(x, s, test, seed: int, c: dict) -> np.ndarray:
    """Mean logit of a few initialisations; no early stopping (the open half is too small to spare a part)."""
    torch.set_num_threads(1)
    x, y, test = torch.from_numpy(x).float(), torch.from_numpy((s > 0).astype(np.float32)), torch.from_numpy(test).float()
    total = 0
    for k in range(c["runs"]):
        torch.manual_seed(seed + k)
        net = AxisMix(x.shape[1], c["units"])
        opt = torch.optim.AdamW(net.parameters(), lr=c["rate"], weight_decay=c["decay"])
        for _ in range(c["steps"]):
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(net(x), y).backward()
            opt.step()
        with torch.no_grad():
            total = total + net(test).numpy()
    return total / c["runs"]
