"""Dream experiment: hidden targets, seals, exclusion rules and exact statistics."""
import copy
import datetime as dt
import json
import math
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from holo_quant.dream_link import __main__ as d

POOL = json.loads((Path(d.__file__).parent / "pool.json").read_text(encoding="utf-8"))


def study(nights=40, controls=10):
    return d.make_study(POOL, dt.date(2027, 1, 10), nights, controls, 0.05)


def answers(public, choose, texts=None):
    records, previous = [], ""
    for k, n in enumerate(public["nights"]):
        text, locked, judged = (texts or {}).get(k, f"сон {k}\n«море»"), f"2027-01-{k:03}T05", f"2027-01-{k:03}T06"
        first = choose(k, n)
        order = [first] + [p for p in n["pictures"] if p != first]
        lock = d.sha([public["study"], previous, n["date"], text, False, False, locked])
        records.append({"date": n["date"], "text": text, "no_recall": False, "leaked": False, "locked_at": locked, "previous": previous, "lock": lock,
                        "order": order, "judged_at": judged, "judgement": d.sha([lock, order, judged])})
        previous = lock
    return {"public": public, "records": records}


def key_of(public, secret):
    return {**secret, "public": public, "log": {n["date"]: "x" for n in secret["nights"] if n["sending"]}}


def test_public_part_and_receiver_page_do_not_contain_the_answers():
    public, secret = study()
    assert set(public["nights"][0]) == {"date", "pictures", "commitment"}
    html = d.page("receiver.html", {"public": public, "images": {}})
    assert not any(n["nonce"] in html for n in secret["nights"]) and '"target"' not in html and "D.secret" not in html
    assert "/*COMMON*/" not in html and "/*DATA*/null" not in html
    themes = {p["id"]: p["theme"] for p in POOL}
    assert all(len({themes[i] for i in n["pictures"]}) == 4 for n in public["nights"])


def test_targets_are_uniform_over_positions_and_unrelated_to_the_condition():
    public, secret = study(8000, 2000)
    place = [n["pictures"].index(s["target"]) for n, s in zip(public["nights"], secret["nights"])]
    for group in (place, [p for p, s in zip(place, secret["nights"]) if s["sending"]], [p for p, s in zip(place, secret["nights"]) if not s["sending"]]):
        e = len(group) / 4
        assert sum((group.count(k) - e) ** 2 / e for k in range(4)) < 25
    assert sum(s["sending"] for s in secret["nights"]) == 6000


def test_every_change_after_sealing_is_detected():
    public, secret = study()
    key, good = key_of(public, secret), answers(public, lambda k, n: n["pictures"][0])
    d.verify(good, key)
    for change in (lambda r, q: r["records"][3].update(text="другое"), lambda r, q: r["records"][3]["order"].reverse(), lambda r, q: r["records"].pop(3),
                   lambda r, q: r["records"][3].update(no_recall=True), lambda r, q: q["nights"][3].update(sending=not q["nights"][3]["sending"]),
                   lambda r, q: q["nights"][3].update(target=next(p for p in public["nights"][3]["pictures"] if p != q["nights"][3]["target"]))):
        r, q = copy.deepcopy(good), copy.deepcopy(key)
        change(r, q)
        with pytest.raises(SystemExit):
            d.verify(r, q)


def test_perfect_and_random_receivers():
    public, secret = study()
    targets, key = [s["target"] for s in secret["nights"]], key_of(public, secret)
    r = d.analyse(answers(public, lambda k, n: targets[k]), key)
    assert r["sending"]["hits"] == 30 and r["control"]["hits"] == 10 and r["significant"]
    del key["log"][next(s["date"] for s in secret["nights"] if s["sending"])]
    assert d.analyse(answers(public, lambda k, n: targets[k]), key)["sending"]["n"] == 29
    rng, false = random.Random(5), 0
    for _ in range(300):
        public, secret = study(50, 10)
        false += d.analyse(answers(public, lambda k, n: rng.choice(n["pictures"])), key_of(public, secret))["significant"]
    assert false <= 27                                                     # exact test: at most 5 % false alarms, 300 studies


def test_statistics():
    assert d.rank_sum_p([1]) == 0.25 and d.rank_sum_p([1, 1]) == 1 / 16 and d.rank_sum_p([4, 4]) == 1
    g = d.group([{"rank": 1}] * 5 + [{"rank": 3}] * 5)
    assert abs(g["p"] - 0.0781269) < 1e-6 and g["low"] < 0.5 < g["high"]
    tail = [sum(math.comb(80, i) * 3 ** (80 - i) for i in range(k, 81)) / 4 ** 80 for k in range(81)]
    assert f"не меньше {next(k for k, t in enumerate(tail) if t <= 0.05)} попаданий" in d.plan(80, 0.05)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_browser_and_python_compute_the_same_seal():
    x = ["a", "сон «море»\n\t\"\\ \u2028 🙂 </script> \x07\x7f", True, False, ["1", "2"]]
    js = f"const D={{public:{{nights:[{{date:'2027-01-01'}}]}}}},window={{addEventListener(){{}}}};{(Path(d.__file__).parent / 'common.js').read_text(encoding='utf-8')};sha({json.dumps(x)}).then(h=>console.log(h))"
    out = subprocess.run([shutil.which("node"), "-e", js], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert re.fullmatch(r"[0-9a-f]{64}", out.stdout.strip()) and out.stdout.strip() == d.sha(x), out.stderr
