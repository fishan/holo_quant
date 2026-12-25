"""Dream experiment: preparation and analysis.

    PYTHONPATH=src python -m holo_quant.dream_link pictures                      download the pictures (public domain, once)
    PYTHONPATH=src python -m holo_quant.dream_link plan --sending 80             what a study of this size can detect
    PYTHONPATH=src python -m holo_quant.dream_link setup NAME --start 2027-01-10 create sender.html and receiver.html
    PYTHONPATH=src python -m holo_quant.dream_link analyse --receiver R.json --key K.json

Everything personal or secret goes to dream_data/ (ignored by git).
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import secrets
import sys
import time
import urllib.request
from pathlib import Path

from scipy.stats import beta, binom, fisher_exact

HERE = Path(__file__).parent
DATA = Path("dream_data")
CHOICES, CHANCE = 4, 0.25
AGENT = {"User-Agent": "image-pool-script/1.0", "AIC-User-Agent": "image-pool-script/1.0"}      # the museum asks programs to send the second header


def canonical(x) -> str:
    """The same text as JavaScript's JSON.stringify for the lists used here."""
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def sha(x) -> str:
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def commitment(study: str, date: str, target: str, sending: bool, nonce: str) -> str:
    return sha([study, date, target, sending, nonce])


# ====================================================================== preparation
def download(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for p in json.loads((HERE / "pool.json").read_text(encoding="utf-8")):
        f = folder / f"{p['id']}.jpg"
        if not f.exists():
            url = f"https://www.artic.edu/iiif/2/{p['image_id']}/full/843,/0/default.jpg"
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
                body = r.read()
            if body[:2] != b"\xff\xd8":
                raise SystemExit(f"{url}: not a JPEG")
            f.write_bytes(body)
            time.sleep(0.2)
    print(f"{len(list(folder.glob('*.jpg')))} pictures in {folder}")


def make_study(pool: list, start: dt.date, nights: int, controls: int, alpha: float, demo: bool = False) -> tuple[dict, dict]:
    """(public part, secret part). Every random choice comes from the operating system's generator."""
    if not 0 <= controls < nights:
        raise SystemExit("the number of control nights must be smaller than the number of nights")
    rng, study = secrets.SystemRandom(), secrets.token_hex(8)
    themes = sorted({p["theme"] for p in pool})
    sending = [True] * (nights - controls) + [False] * controls
    rng.shuffle(sending)
    public, secret = [], []
    for k in range(nights):
        date = (start + dt.timedelta(days=k)).isoformat()
        shown = [rng.choice([p["id"] for p in pool if p["theme"] == t]) for t in rng.sample(themes, CHOICES)]
        target, nonce = shown[secrets.randbelow(CHOICES)], secrets.token_hex(16)
        public.append({"date": date, "pictures": shown, "commitment": commitment(study, date, target, sending[k], nonce)})
        secret.append({"date": date, "target": target, "sending": sending[k], "nonce": nonce})
    return ({"study": study, "demo": demo, "alpha": alpha, "sending_nights": nights - controls, "control_nights": controls, "nights": public},
            {"study": study, "nights": secret})


def page(name: str, data: dict) -> str:
    text = (HERE / name).read_text(encoding="utf-8").replace("/*COMMON*/", (HERE / "common.js").read_text(encoding="utf-8"))
    return text.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))


def setup(a) -> None:
    folder, pictures = DATA / a.name, DATA / "pictures"
    if folder.exists():
        raise SystemExit(f"{folder} exists; a study is never overwritten")
    pool = json.loads((HERE / "pool.json").read_text(encoding="utf-8"))
    missing = [p["id"] for p in pool if not (pictures / f"{p['id']}.jpg").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} pictures are missing; run the command 'pictures' first")
    public, secret = make_study(pool, dt.date.fromisoformat(a.start), a.nights, a.controls, a.alpha, a.demo)
    images = {p["id"]: "data:image/jpeg;base64," + base64.b64encode((pictures / f"{p['id']}.jpg").read_bytes()).decode() for p in pool}
    for role, data in (("receiver", {"public": public, "images": images}), ("sender", {"public": public, "secret": secret, "images": images})):
        (folder / role).mkdir(parents=True)
        (folder / role / f"{role}.html").write_text(page(f"{role}.html", data), encoding="utf-8")
    print(f"Исследование {public['study']}: ночи {public['nights'][0]['date']} — {public['nights'][-1]['date']}, с отправкой {public['sending_nights']}, "
          f"контрольных {public['control_nights']}, порог p < {public['alpha']}.\n"
          f"Получателю — только {folder / 'receiver' / 'receiver.html'}\nОтправителю — только {folder / 'sender' / 'sender.html'} (внутри ответы: получатель не открывает)")
    print(plan(public["sending_nights"], public["alpha"]))


def plan(n: int, alpha: float) -> str:
    k = int(binom.isf(alpha, n, CHANCE)) + 1
    rows = ", ".join(f"{p:.0%} → {binom.sf(k - 1, n, p):.0%}" for p in (0.30, 0.35, 0.40, 0.45, 0.50))
    return (f"При {n} зачтённых ночах с отправкой и пороге {alpha} нужно не меньше {k} попаданий ({k / n:.0%}; случайно в среднем 25%).\n"
            f"Шанс заметить эффект при истинной доле попаданий: {rows}.")


# ====================================================================== analysis
def verify(receiver: dict, key: dict) -> list[dict]:
    """Checks every seal and returns one row per planned night."""
    public = receiver["public"]
    if key["study"] != public["study"] or key["public"] != public:
        raise SystemExit("the two files belong to different studies")
    secret = {n["date"]: n for n in key["nights"]}
    records, previous = {}, ""
    for r in receiver["records"]:
        if r["previous"] != previous or sha([public["study"], previous, r["date"], r["text"], r["no_recall"], r["leaked"], r["locked_at"]]) != r["lock"]:
            raise SystemExit(f"{r['date']}: the dream record was changed after it had been sealed")
        previous = r["lock"]
        if r.get("order") and (sha([r["lock"], r["order"], r["judged_at"]]) != r["judgement"] or r["judged_at"] < r["locked_at"]):
            raise SystemExit(f"{r['date']}: the ranking was changed after it had been sealed")
        if r["date"] in records:
            raise SystemExit(f"{r['date']}: two records for one night")
        records[r["date"]] = r
    if set(records) - {n["date"] for n in public["nights"]}:
        raise SystemExit("a record for a night outside the plan")
    rows = []
    for n in public["nights"]:
        s, r = secret[n["date"]], records.get(n["date"])
        if commitment(public["study"], n["date"], s["target"], s["sending"], s["nonce"]) != n["commitment"] or s["target"] not in n["pictures"]:
            raise SystemExit(f"{n['date']}: the target does not match the seal made before the study")
        why = ("нет записи" if r is None else "снов не помню" if r["no_recall"] else "получатель узнал о картинке" if r["leaked"] else
               "картинки не оценены" if not r.get("order") else "отправитель не смотрел" if s["sending"] and n["date"] not in key["log"] else "")
        if not why and sorted(r["order"]) != sorted(n["pictures"]):
            raise SystemExit(f"{n['date']}: the ranking does not contain the four pictures of the night")
        rows.append({"date": n["date"], "sending": s["sending"], "excluded": why, "rank": None if why else r["order"].index(s["target"]) + 1})
    return rows


def rank_sum_p(ranks: list[int]) -> float:
    """Exact probability of a rank sum this small or smaller by chance."""
    ways = {0: 1}
    for _ in ranks:
        new: dict = {}
        for s, w in ways.items():
            for r in range(1, CHOICES + 1):
                new[s + r] = new.get(s + r, 0) + w
        ways = new
    return sum(w for s, w in ways.items() if s <= sum(ranks)) / CHOICES ** len(ranks)


def group(rows: list[dict]) -> dict:
    ranks = [r["rank"] for r in rows]
    n, h = len(ranks), ranks.count(1)
    if not n:
        return {"n": 0, "hits": 0, "p": 1.0, "rank_p": 1.0, "low": 0.0, "high": 1.0}
    return {"n": n, "hits": h, "p": float(binom.sf(h - 1, n, CHANCE)), "rank_p": rank_sum_p(ranks), "mean_rank": sum(ranks) / n,
            "low": float(beta.ppf(0.025, h, n - h + 1)) if h else 0.0, "high": float(beta.ppf(0.975, h + 1, n - h)) if h < n else 1.0}


def analyse(receiver: dict, key: dict) -> dict:
    rows, public = verify(receiver, key), receiver["public"]
    valid = [r for r in rows if not r["excluded"]]
    a, b = group([r for r in valid if r["sending"]]), group([r for r in valid if not r["sending"]])
    difference = float(fisher_exact([[a["hits"], a["n"] - a["hits"]], [b["hits"], b["n"] - b["hits"]]], alternative="greater")[1])
    return {"study": public["study"], "demo": public["demo"], "alpha": public["alpha"], "sending": a, "control": b, "difference_p": difference,
            "significant": a["p"] < public["alpha"], "rows": rows}


def report(r: dict) -> str:
    a, b = r["sending"], r["control"]
    line = lambda g: f"{g['hits']} из {g['n']} ({g['hits'] / max(g['n'], 1):.0%}; 95% интервал {g['low']:.0%}–{g['high']:.0%}), p = {g['p']:.4f}"   # noqa: E731
    L = ["*** ДЕМОНСТРАЦИЯ, НЕ РЕЗУЛЬТАТ ***"] if r["demo"] else []
    L += [f"Исследование {r['study']}. Печати всех ночей сошлись.", "", f"ГЛАВНЫЙ КРИТЕРИЙ. Ночи с отправкой: {line(a)}; порог {r['alpha']}, случайно 25%."]
    if r["significant"]:
        L += ["Попаданий больше, чем объясняет случай. Это ещё не доказательство передачи: сначала искать утечку и ошибку, затем повторить опыт",
              "с независимым хранителем и более строгим порогом."]
    else:
        L += [f"Передача не обнаружена. Данные совместимы с долей попаданий до {a['high']:.0%}: более слабый эффект этот опыт исключить не может."]
    L += ["", "Дополнительно (на вывод не влияет):", f"  контрольные ночи: {line(b)}", f"  по местам 1–4, ночи с отправкой: p = {a['rank_p']:.4f}",
          f"  с отправкой больше, чем в контрольных: p = {r['difference_p']:.4f}", "", "Незачтённые ночи:"]
    out = [f"  {x['date']}: {x['excluded']}" for x in r["rows"] if x["excluded"]]
    return "\n".join(L + (out or ["  нет"]))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="dream_link", description="Опыт с передачей картинки во сне")
    s = p.add_subparsers(dest="command", required=True)
    s.add_parser("pictures")
    q = s.add_parser("plan")
    q.add_argument("--sending", type=int, default=80)
    q.add_argument("--alpha", type=float, default=0.05)
    q = s.add_parser("setup")
    q.add_argument("name")
    q.add_argument("--start", required=True, help="дата первого вечера, ГГГГ-ММ-ДД")
    q.add_argument("--nights", type=int, default=100)
    q.add_argument("--controls", type=int, default=20)
    q.add_argument("--alpha", type=float, default=0.05)
    q.add_argument("--demo", action="store_true", help="любая ночь доступна в любое время, результат не считается")
    q = s.add_parser("analyse")
    q.add_argument("--receiver", type=Path, required=True)
    q.add_argument("--key", type=Path, required=True)
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")                 # the Windows console default cannot print every character
    if a.command == "pictures":
        download(DATA / "pictures")
    elif a.command == "plan":
        print(plan(a.sending, a.alpha))
    elif a.command == "setup":
        setup(a)
    else:
        print(report(analyse(*(json.loads(f.read_text(encoding="utf-8")) for f in (a.receiver, a.key)))))


if __name__ == "__main__":
    main()
