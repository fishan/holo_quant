"""Is there a correlation of B1 and B2 of ANY kind at the moment A is turned? Three checks that use the order of the single runs and never look at the results of A.

A link between B1 and B2 that appears when A is read is of a random kind each time, "equal" or "different", so their share of 50 % does not show it. It would show if

    clumps in time      the kind lasts for more than one run: neighbouring runs are alike (runs i, i + 1; and sums over 16 runs scatter more than coin tosses)
    clumps in space     the kind is common to triples whose A are turned at the same moment
    shift               B1 = B2 answers to the turn of A in one of the 10 circuits before or after its own (one circuit lasts about 0.3 s)
    number              B1 = B2 changes with the number of A of the OTHER triples that are turned at the same moment

Rules, fixed before the main run. Only circuits with B read along 90 degrees and triples with a link count; circuits with A read and not read are taken together. Reference: the turns are reshuffled
among the slots of the same kind, as the plan itself did. Five statistics (clumps in time have two), "shift" is the largest of its 20 places; each p is multiplied by 5, a signal is p < 0.01. It is
crosstalk or a memory of the chip if triples without a link show it as well. Together with the four main questions this is a second family of tests: each family has 1 % of false alarms.

Assumed, not confirmed by IQM: the results of a circuit are given in the order of the runs, and the circuits of a job are executed one after another in the order in which they were sent.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

WINDOW, FAR = 16, 10
NAMES = ("neighbours", "windows", "between triples", "shift", "number")


def signs(plan: dict, job: int, raw: dict) -> np.ndarray:
    """+1 if B1 = B2, -1 if not [circuit in the order of execution, run, triple]"""
    n, at, out = len(plan["paths"]), {0: 0, 1: 0}, []
    x = [np.unpackbits(raw[k], axis=-1, count=n * (2 + r)).reshape(*raw[k].shape[:2], n, 2 + r) for r, k in enumerate(("not_read", "read"))]
    for k in plan["order"][job]:
        v = x[k % 2][at[k % 2]]
        at[k % 2] += 1
        out.append(1 - 2 * (v[..., 0] ^ v[..., 1]).astype(np.int8))
    return np.array(out)


def features(s: np.ndarray) -> dict:
    """[circuit, triple] or [circuit, couple of triples]"""
    z = s.astype(np.float32)
    share = z.mean(1)
    z = z - share[:, None]
    n = z.shape[1] // WINDOW * WINDOW
    sums = z[:, :n].reshape(len(z), -1, WINDOW, z.shape[2]).sum(2)
    couples = list(combinations(range(z.shape[2]), 2))
    return {"share": share / 2, "neighbours": (z[:, 1:] * z[:, :-1]).mean(1), "windows": (sums ** 2).mean(1) / WINDOW,
            "between triples": np.stack([(z[..., g] * z[..., h]).mean(1) for g, h in couples], 1), "couples": np.array(couples)}


def centred(y: np.ndarray, use: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Mean of every group removed, zero where the cell does not count"""
    out = np.zeros(y.shape)
    for k in np.unique(group[use]):
        m = use & (group == k)
        out[m] = y[m] - y[m].mean()
    return out


def test(plan: dict, raws: list[dict], jobs: list[int], triples: list[int], kinds: tuple[int, ...], draws: int = 2000, seed: int = 0) -> dict:
    rng, total, size = np.random.default_rng(seed), None, np.zeros(5)
    for raw, j in zip(raws, jobs):
        f = features(signs(plan, j, raw)[..., triples])
        cells, order = np.array(plan["cells"][j])[:, triples], np.array(plan["order"][j])
        slot, read = order // 2, order % 2
        turn = np.tile(cells[..., 2], (draws + 1, 1, 1)).astype(np.int8)                       # [draw, slot, triple]; draw 0 is the real order
        for g in range(len(triples)):
            for k, d in {(int(a), int(b)) for a, b in cells[:, g, :2]}:
                m = np.nonzero((cells[:, g, :2] == (k, d)).all(1))[0]
                turn[1:, m, g] = rng.permuted(turn[1:, m, g], axis=1)
        t = turn[:, slot]                                                                     # [draw, circuit, triple]
        kind, along = cells[slot][..., 0], cells[slot][..., 1]
        linked = np.isin(kind, kinds)
        use, group = linked & (along == 1), kind * 2 + read[:, None]
        share, near, window = (centred(f[k], use, group) for k in ("share", "neighbours", "windows"))
        a, b = f["couples"].T
        both = use[:, a] & use[:, b]
        between = centred(f["between triples"], both, np.zeros(both.shape, int))
        sign, on = ((2 * t - 1) * linked).astype(np.float32), (t * linked).astype(np.float32)
        add = lambda y, x: x.reshape(len(x), -1) @ y.astype(np.float32).ravel()              # noqa: E731    sum over circuits and triples for every draw
        shifted = [add(share[max(0, -k):len(share) - max(0, k)], sign[:, max(0, k):len(share) + min(0, k)]) for k in range(-FAR, FAR + 1) if k]
        parts = np.stack([add(near, sign), add(window, sign), add(between, (t[..., a] * t[..., b]).astype(np.float32)), *shifted, add(share, on.sum(-1, keepdims=True) - on)], 1).astype(float)
        total = parts if total is None else total + parts
        size += [use.sum(), use.sum(), both.sum(), use.sum(), use.sum()]
    sd = total.std(0)
    z = np.abs((total - total.mean(0)) / np.where(sd > 1e-15, sd, np.inf))
    family, out = [slice(0, 1), slice(1, 2), slice(2, 3), slice(3, 3 + 2 * FAR), slice(3 + 2 * FAR, None)], {}
    for name, place, n in zip(NAMES, family, size):
        largest = z[:, place].max(1)
        out[name] = {"p": float(min(1, 5 * (largest >= largest[0]).mean())), "z": float(largest[0])}
        if name == "shift":
            k = int(z[0, place].argmax())
            out[name]["circuits"] = k - FAR + (k >= FAR)
    return out


LABEL = {"neighbours": "слипание: соседние запуски похожи", "windows": f"слипание: по {WINDOW} запусков подряд", "between triples": "слипание: тройки в один момент",
         "shift": f"сдвиг: повороты до {FAR} схем раньше и позже", "number": "накопление: сколько А повернули сразу"}


def report(r: dict) -> list[str]:
    L = ["", "Корреляция Б1 и Б2 любого вида в момент поворота, без ответов А (порог p < 0.01):", f"  {'':<48}{'со связью':<14}без связи"]
    for name in NAMES:
        a, b = r["with a link"][name], r["without a link"][name]
        L.append(f"  {LABEL[name]:<48}{'p = ' + format(a['p'], '.3g'):<14}p = {b['p']:.3g}" + (f"   (сдвиг {a['circuits']:+d} схем)" if name == "shift" and a["p"] < 0.01 else ""))
    return L


# ====================================================================== artificial runs
def draw(plan: dict, prob: np.ndarray, job: int, rng, effect: str = "none", size: float = 0.0) -> dict:
    """Single runs as the machine returns them. Artificial effects, only for triples with a link unless it is crosstalk; ``size`` is a share of runs:
    turn / read / crosstalk    B1 = B2 more often when A is turned (always / only if A is read / also without a link)
    clumps                     when A is turned, the kind is taken over from the run before
    together                   triples with A turned share one kind
    earlier                    B1 = B2 more often if A will be turned in the NEXT circuit
    number                     B1 = B2 more often by ``size`` for every other A turned"""
    cells, shots, out, order = np.array(plan["cells"][job]), plan["shots"], {"not_read": [], "read": []}, plan["order"][job]
    on = cells[..., 2] * (np.isin(cells[..., 0], (1, 2)) if effect != "crosstalk" else 1)       # [slot, triple]
    for i, c in enumerate(order):
        slot, read = divmod(c, 2)
        k, d, t = cells[slot].T
        p = prob[np.arange(len(k)), k, d, t].reshape(len(k), 8)
        v = np.minimum((rng.random((shots, len(k), 1)) > p.cumsum(-1)[None]).sum(-1), 7)
        a, b1, b2 = v >> 2, (v >> 1) & 1, v & 1
        here, ahead = on[slot] * d, on[order[i + 1] // 2] * d if i + 1 < len(order) else 0 * d
        share = {"turn": here, "crosstalk": here, "read": here * read, "earlier": ahead * np.isin(k, (1, 2)), "number": (on[slot].sum() - on[slot]) * d * np.isin(k, (1, 2))}.get(effect, 0 * d)
        hit = rng.random(b1.shape) < 2 * size * share                                          # a half of them is equal anyway
        b2 = np.where(hit, b1, b2)
        if effect in ("clumps", "together"):
            hit = rng.random(b1.shape) < size * here
            same = b1 == b2
            if effect == "clumps":
                for r in range(1, shots):
                    same[r] = np.where(hit[r], same[r - 1], same[r])
            else:
                same = np.where(hit, rng.random((shots, 1)) < 0.5, same)
            b2 = np.where(same, b1, 1 - b1)
        bits = np.stack([b1, b2, a][:2 + read], -1).reshape(shots, -1).astype(np.uint8)
        out["read" if read else "not_read"].append(np.packbits(bits, axis=-1))
    return {k: np.array(v) for k, v in out.items()}
