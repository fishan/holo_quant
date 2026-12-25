"""POST HOC (after the registered analysis; does not change its verdicts): is the entanglement-only signal far from resonance a reading error?

Test 1 (pattern). A reading error of the listener that depends on the partner's OUTCOME gives shift = eps * dE with one eps for both settings of the
listener. A listener that hears the partner's SETTING has no reason to follow dE. All far links are tested together.

Test 2 (are there such errors?). In product states (series b) they leave an extra correlation E(AB) - <A><B>, the same for all four settings.
With D0, D1 = change of the misreading 0 -> 1 and 1 -> 0 caused by the partner's outcome: entangled pairs give eps = (D0 + D1) / 4, product states give
extra = (D0 - D1) / 2. The first version of this test assumed D1 = 0 and predicted eps from series b; that prediction FAILED (see the output). Without
the assumption series b shows that the errors exist, but cannot predict eps.

    PYTHONPATH=src python -m holo_quant.qhkc_ibm.diagnostics > reports/QHKC_ibm/diagnostics_posthoc.txt
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2, pearsonr, spearmanr

from . import records, study

ROOT = Path("datasets/external_qhkc/ibm_nosignal")


def slope(r: records.Records, g: int, side: int) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    own, speaker = r.setting[:, :, g, side], r.setting[:, :, g, 1 - side]
    shift, var = study.contrast(r.zeros[:, :, g, side], own, speaker)
    de = study.contrast(r.corr[:, :, g], own, speaker)[0]
    w = (de ** 2 / var).sum()
    return (shift * de / var).sum() / w, 1 / w, shift, var, de


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for device in ("kyoto", "brisbane", "sherbrooke", "kyiv"):
        (rec, arc, _, pairs), (_, arc_b, _, pairs_b) = records.SETS[device, "a"], records.SETS[device, "b"]
        a, b, (f, _) = records.read(ROOT, rec, arc), records.read(ROOT, rec, arc_b), records.chip(ROOT, rec, device)
        for g, (x, y) in enumerate(pairs):
            if (x, y) not in pairs_b:
                continue
            e = [slope(a, g, side) for side in (0, 1)]
            z = b.zeros[:, :, g]
            extra = b.corr[:, :, g] - (2 * z[..., 0] - 1) * (2 * z[..., 1] - 1)              # per circuit
            jobs = extra.mean(1)
            cell = [extra[(b.setting[:, :, g, 0] == i) & (b.setting[:, :, g, 1] == j)] for i in (0, 1) for j in (0, 1)]
            v = np.array([c.var(ddof=1) / len(c) for c in cell])
            by = [c.mean() for c in cell]
            same = float(chi2.sf(((by - np.average(by, weights=1 / v)) ** 2 / v).sum(), 3))
            rows.append({"device": device, "pair": (x, y), "df": abs(f[x] - f[y]), "sum": e[0][0] + e[1][0], "sum_se": math.sqrt(e[0][1] + e[1][1]),
                         "predicted": extra.mean() / 2, "predicted_se": jobs.std(ddof=1) / math.sqrt(len(jobs)) / 2, "by": by, "same": same, "e": e})
    print("ПРОВЕРКА ПОСЛЕ ПРОГОНА, на итоги предсказаний не влияет.\n")
    far = [r for r in rows if r["df"] >= 30]
    print("1. РИСУНОК СДВИГА, запутанные пары от 30 МГц: пропорционален ли он изменению корреляции dE?\n")
    whole = rest = plain = 0.0
    for r in far:
        for eps, _, shift, v, de in r["e"]:
            whole, rest = whole + (shift ** 2 / v).sum(), rest + ((shift - eps * de) ** 2 / v).sum()
            mean = (shift / v).sum() / (1 / v).sum()
            plain += ((shift - mean) ** 2 / v).sum()
    n = 2 * len(far)
    print(f"  сдвига нет вообще:                             хи-квадрат {whole:6.0f} на {2 * n} (p = {chi2.sf(whole, 2 * n):.1e})")
    print(f"  сдвиг одинаков при обеих настройках слушателя: хи-квадрат {plain:6.0f} на {n} (p = {chi2.sf(plain, n):.1e})")
    print(f"  сдвиг = eps * dE (ошибка чтения от исхода):    хи-квадрат {rest:6.0f} на {n} (p = {chi2.sf(rest, n):.2f})\n")
    print("Сдвиги далёких пар, 1e-4 (слушатель: сдвиг при dE):")
    for r in sorted(far, key=lambda r: -max(abs(e[0]) for e in r["e"])):
        for side, (eps, _, shift, v, de) in enumerate(r["e"]):
            print(f"  {r['device']:11s}{r['pair'][side]:4d} <- {r['pair'][1 - side]:4d}  " + "   ".join(f"{1e4 * a:+6.1f} ± {1e4 * math.sqrt(b):.1f} при dE = {c:+.2f}" for a, b, c in zip(shift, v, de)))
    print("\n2. ЕСТЬ ЛИ ТАКИЕ ОШИБКИ ЧТЕНИЯ у тех же кубитов без запутанности (другой прогон)?\n")
    print(f"{'пара':22s}{'лишняя корреляция по четырём настройкам, 1e-4':>48s}{'p одинаковости':>17s}{'среднее':>16s}")
    for r in far:
        print(f"{r['device'] + ' ' + str(r['pair'][0]) + '-' + str(r['pair'][1]):22s}{' '.join(f'{1e4 * v:+9.1f}' for v in r['by']):>48s}{r['same']:17.2g}{2e4 * r['predicted']:+9.1f} ± {2e4 * r['predicted_se']:.1f}")
    s, p = np.array([r["sum"] for r in far]), np.array([r["predicted"] for r in far])
    var = np.array([r["sum_se"] ** 2 + r["predicted_se"] ** 2 for r in far])
    print("\n3. НЕСБЫВШЕЕСЯ ПРЕДСКАЗАНИЕ (при D1 = 0): сумма двух eps запутанной пары = половина лишней корреляции без запутанности\n")
    print("  измерено / предсказано, 1e-4: " + "; ".join(f"{1e4 * a:+.1f} / {1e4 * b:+.1f}" for a, b in zip(s, p)))
    print(f"  хи-квадрат {((s - p) ** 2 / var).sum():.0f} на {len(far)}: отвергнуто. Корреляция Пирсона {pearsonr(s, p)[0]:.2f} (p = {pearsonr(s, p)[1]:.2f}), Спирмена {spearmanr(s, p)[0]:.2f} (p = {spearmanr(s, p)[1]:.2f}).")


if __name__ == "__main__":
    main()
