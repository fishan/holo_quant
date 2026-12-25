"""Stage E, analysis side: AxisManifold (the owner's layer, used as is) and classical baselines.

Reads the PUBLIC package and the labels of the training / validation split only; returns scores of the test series. Imports no physics
and never sees test labels, laws, likelihood ratios or the category of a data set.

Every trained method gets the same training and validation series and the same number of tried settings; the setting is chosen by the
validation loss, neural networks stop early on the same loss and are averaged over the same number of initialisations.
"""
from __future__ import annotations

import os
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from torch import nn

from ..holographic.vectron import VectronHoloEngine
from ..qhkc_sim.export import read_package
from .axis_manifold import AxisManifold

METHODS = ("matched_filter", "holo_memory", "logistic", "logistic_products", "boosting", "mlp", "axis_layer", "axis_network")
NEURAL = ("mlp", "axis_layer", "axis_network")
ABLATIONS = {"axis_no_routers": "routers", "axis_no_curve": "P"}        # parameter groups frozen at zero from outside; the class is untouched


def load(public, labels) -> tuple[dict, dict]:
    x = {k.split("/")[1]: v.astype(np.float32) for k, v in read_package(public, groups=("bob", "series"))["arrays"].items()}
    y = {k.split("/")[1]: v.astype(np.int64) for k, v in read_package(labels, groups=("truth",))["arrays"].items()}
    if set(y) != {"train", "val"}:
        raise ValueError("the analysis may see the labels of the training and validation splits only")
    return x, y


def log_loss(score: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.logaddexp(0, np.where(y == 1, -score, score))))


# ---------------------------------------------------------------------- closed-form methods
def matched_filter(x, y, *_):
    w = x["train"][y["train"] == 1].mean(0) - x["train"][y["train"] == 0].mean(0)
    return x["test"] @ w, {}


def holo_memory(x, y, seed, c):
    """HoloEngine's phase-only binding: cell vectors v_i = bind(role_i, value), record R = sum x_i v_i, class memories = means of the
    training records, score = <R, M_1 - M_0> / D. No resonance, adaptation or state: a linear memory."""
    rng = np.random.default_rng(seed)
    n = x["train"].shape[1]
    v = VectronHoloEngine.bind(rng.normal(size=(n, c["holo_dimension"])), rng.normal(size=c["holo_dimension"]))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    w = x["train"][y["train"] == 1].mean(0) - x["train"][y["train"] == 0].mean(0)
    return x["test"] @ (v @ (v.T @ w)), {}


# ---------------------------------------------------------------------- tuned classical methods
def products(x):
    i, j = np.triu_indices(x.shape[1], 1)
    return np.concatenate([x, x[:, i] * x[:, j]], axis=1)


def logistic(x, y, seed, c, features=lambda a: a):
    f = {k: features(v) for k, v in x.items()}
    best = None
    for strength in c["logistic_C"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = LogisticRegression(C=strength, max_iter=200, tol=1e-3).fit(f["train"], y["train"])
        loss = log_loss(m.decision_function(f["val"]), y["val"])
        if best is None or loss < best[0]:
            best = loss, strength, m
    return best[2].decision_function(f["test"]), {"C": best[1], "val_loss": best[0]}


def boosting(x, y, seed, c):
    best = None
    for leaves, rate in c["boosting"]:
        m = HistGradientBoostingClassifier(max_leaf_nodes=leaves, learning_rate=rate, max_iter=300, l2_regularization=1.0, early_stopping=False, random_state=seed)
        m.fit(x["train"], y["train"])
        staged = [log_loss(s.ravel(), y["val"]) for s in m.staged_decision_function(x["val"])]
        k = int(np.argmin(staged))
        if best is None or staged[k] < best[0]:
            best = staged[k], (leaves, rate, k + 1), m, k
    test = next(s for i, s in enumerate(best[2].staged_decision_function(x["test"])) if i == best[3])
    return test.ravel(), {"leaves, rate, rounds": best[1], "val_loss": best[0]}


# ---------------------------------------------------------------------- neural networks
def build(kind: str, d: int, width: int) -> nn.Module:
    if kind == "mlp":
        return nn.Sequential(nn.Linear(d, width), nn.Tanh(), nn.Linear(width, 1))
    if kind == "axis_layer":
        return AxisManifold(d, 1)
    net = nn.Sequential(AxisManifold(d, width), AxisManifold(width, 1))
    if kind in ABLATIONS:                                                    # no routers: theta = 0; no curve: P0 = P1 = P2 = 0
        for name, p in net.named_parameters():
            if ABLATIONS[kind] in name.split(".", 1)[1]:
                nn.init.zeros_(p)
                p.requires_grad_(False)
    return net


def train(kind, x, y, width, rate, decay, seed, c):
    torch.manual_seed(seed)
    net = build(kind, x["train"].shape[1], width)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=rate, weight_decay=decay)
    loss_f = nn.BCEWithLogitsLoss()
    xt, yt, xv = torch.from_numpy(x["train"]), torch.from_numpy(y["train"]).float(), torch.from_numpy(x["val"])
    gen = torch.Generator().manual_seed(seed)
    best, state, wait = np.inf, None, 0
    batch = min(c["batch"], len(xt) // 8)
    for epoch in range(c["epochs"]):
        net.train()
        for idx in torch.randperm(len(xt), generator=gen).split(batch):
            opt.zero_grad(set_to_none=True)
            loss_f(net(xt[idx])[:, 0], yt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = log_loss(net(xv)[:, 0].numpy(), y["val"])
        if v < best - 1e-5:
            best, state, wait = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= c["patience"]:
                break
    net.load_state_dict(state)
    with torch.no_grad():
        return net(torch.from_numpy(x["test"]))[:, 0].numpy().astype(float), best, sum(p.numel() for p in net.parameters() if p.requires_grad)


def network(kind, x, y, seed, c):
    tried = []
    for i, (width, rate, decay) in enumerate(c["networks"][kind]):
        s, v, size = train(kind, x, y, width, rate, decay, seed, c)
        tried.append((v, i, s, size))
    v, i, s, size = min(tried, key=lambda t: t[0])
    runs = [s] + [train(kind, x, y, *c["networks"][kind][i], seed + 1000 * k, c)[0] for k in range(1, c["initialisations"])]
    return np.mean(runs, axis=0), {"setting": c["networks"][kind][i], "val_loss": v, "parameters": size, "runs": np.array(runs)}


def ablation(public, labels, kind: str, setting, n_train: int, seed: int, c: dict) -> np.ndarray:
    """The axis network without one of its parts, trained like the final axis network (same setting and initialisations)."""
    torch.set_num_threads(1)
    x, y = load(public, labels)
    x = {"train": x["train"][:n_train], "val": x["val"][: n_train // 4], "test": x["test"]}
    y = {"train": y["train"][:n_train], "val": y["val"][: n_train // 4]}
    return np.mean([train(kind, x, y, *setting, seed + 1000 * k, c)[0] for k in range(c["initialisations"])], axis=0)


def analyse(public, labels, method: str, n_train: int, seed: int, c: dict) -> tuple[np.ndarray, dict]:
    """Scores of the test series (larger: class 1). The first n_train training and n_train / 4 validation series are used."""
    torch.set_num_threads(1)
    x, y = load(public, labels)
    x = {"train": x["train"][:n_train], "val": x["val"][: n_train // 4], "test": x["test"]}
    y = {"train": y["train"][:n_train], "val": y["val"][: n_train // 4]}
    if method in NEURAL:
        return network(method, x, y, seed, c)
    if method == "logistic_products":
        return logistic(x, y, seed, c, products)
    return {"matched_filter": matched_filter, "holo_memory": holo_memory, "logistic": logistic, "boosting": boosting}[method](x, y, seed, c)
