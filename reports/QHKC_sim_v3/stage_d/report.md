# QHKC-sim v3, этап D: модель де Бройля–Бома (таблицы прогона)

Коммит `d44bb3fed18bd5350974ff5e6bb7ff25f316d82b`, 1459 с.

Уравнение ведения нелокально по определению теории (категория 3). Сигнал вне равновесия — контроль, а не находка.

## Предсказания

| | Предсказание | Итог |
|---|---|---|
| B1 | the analytic two-particle wave function and its trajectories agree with an independent grid solution of the Pauli equation (density <= 1e-5 of the maximum, trajectories: median <= 1e-3, 99 % <= 0.02 packet widths at t = 0) | выполнено |
| B2 | equivariance: ensembles that start in quantum equilibrium stay distributed as |psi|^2 (Kolmogorov-Smirnov, smallest p times the number of tests > 0.01), for both guidance laws, two states and all orders of the magnets | выполнено |
| B3 | in equilibrium the outcomes reproduce quantum mechanics: correlators and Bob's frequencies within 4.5 sigma for every setting, CHSH within 4 sigma of 2 sqrt 2 | выполнено |
| B4 | no signal in equilibrium although single pairs are nonlocal: changing Alice's magnet flips Bob's outcome in a finite fraction of the SAME pairs (> 0.1 for some change, equal to the closed form within 4.5 sigma; pair by pair the outcomes follow the exact rule, at most 1e-4 exceptions), but equally often in both directions (smallest McNemar p times the number of tests > 0.01) | выполнено |
| B5 | out of equilibrium Bob's frequency depends on Alice's magnet and equals the closed form within 4.5 sigma; the effect exceeds 10 standard errors for displacements >= 0.25; a symmetric change of width gives none | выполнено |
| B6 | the signal runs only through the nonlocal term of the guidance law: with guidance by the own reduced state, with a product state, or with Alice acting after Bob's packets have separated, not a single outcome of Bob changes; with local guidance CHSH <= 2 | выполнено |
| B7 | the guidance law with spin current has the same equilibrium statistics (part of B2-B4) but other trajectories: more than 1 % of individual pairs give another outcome for some setting | выполнено |
| B8 | relaxation: in the 16-mode box the coarse-grained H falls below half within one period 2 pi for every phase set, with a mean time constant between 2 and 8 (published: about 4), and an equilibrium ensemble stays at the sampling-noise level | выполнено |

## Независимое решение на сетке

| Случай | норма | плотность | траектории: медиана | 99 % | max |
|---|---|---|---|---|---|
| singlet, together | 4.8e-14 | 6.2e-14 | 1.2e-04 | 2.7e-03 | 7.5e-03 |
| random state, A first | 4.7e-14 | 5.0e-14 | 1.1e-04 | 1.4e-03 | 2.3e-03 |

## Равновесие

| Состояние, порядок, закон | Алиса | E | E (КМ) | P(B=+) | P(B=+) (КМ) | KS A | KS B |
|---|---|---|---|---|---|---|---|
| singlet, A first, convective | none |  |  | 0.5000 | 0.5000 | 0.55 | 0.86 |
| singlet, A first, convective | 60/0 | -1.0000 | -1.0000 | 0.5029 | 0.5000 | 0.31 | 0.33 |
| singlet, A first, convective | 105/0 | -0.7103 | -0.7071 | 0.5012 | 0.5000 | 0.02 | 0.78 |
| singlet, A first, convective | 150/0 | -0.0111 | +0.0000 | 0.5000 | 0.5000 | 0.03 | 0.86 |
| singlet, A first, convective | 20/75 | -0.5458 | -0.5465 | 0.5001 | 0.5000 | 0.58 | 0.89 |
| singlet, together, convective | none |  |  | 0.5024 | 0.5000 | 0.61 | 0.25 |
| singlet, together, convective | 60/0 | -1.0000 | -1.0000 | 0.5017 | 0.5000 | 0.55 | 0.27 |
| singlet, together, convective | 105/0 | -0.7047 | -0.7071 | 0.5014 | 0.5000 | 0.81 | 0.40 |
| singlet, together, convective | 150/0 | +0.0022 | +0.0000 | 0.5024 | 0.5000 | 0.40 | 0.25 |
| singlet, together, convective | 20/75 | -0.5488 | -0.5465 | 0.5021 | 0.5000 | 0.73 | 0.22 |
| singlet, B first, convective | none |  |  | 0.5004 | 0.5000 | 0.66 | 0.52 |
| singlet, B first, convective | 60/0 | -1.0000 | -1.0000 | 0.5004 | 0.5000 | 0.98 | 0.52 |
| singlet, B first, convective | 105/0 | -0.7063 | -0.7071 | 0.5004 | 0.5000 | 0.83 | 0.52 |
| singlet, B first, convective | 150/0 | -0.0040 | +0.0000 | 0.5004 | 0.5000 | 0.28 | 0.52 |
| singlet, B first, convective | 20/75 | -0.5470 | -0.5465 | 0.5004 | 0.5000 | 0.28 | 0.52 |
| partial, A first, convective | none |  |  | 0.6777 | 0.6768 | 0.39 | 0.79 |
| partial, A first, convective | 60/0 | +0.7835 | +0.7803 | 0.6785 | 0.6768 | 0.93 | 0.76 |
| partial, A first, convective | 105/0 | +0.4691 | +0.4621 | 0.6767 | 0.6768 | 0.48 | 0.28 |
| partial, A first, convective | 150/0 | -0.1155 | -0.1268 | 0.6765 | 0.6768 | 0.53 | 0.68 |
| partial, A first, convective | 20/75 | +0.5245 | +0.5241 | 0.6778 | 0.6768 | 0.06 | 0.52 |
| partial, together, convective | none |  |  | 0.6771 | 0.6768 | 0.72 | 0.40 |
| partial, together, convective | 60/0 | +0.7900 | +0.7803 | 0.6773 | 0.6768 | 0.69 | 0.68 |
| partial, together, convective | 105/0 | +0.4599 | +0.4621 | 0.6764 | 0.6768 | 0.64 | 0.63 |
| partial, together, convective | 150/0 | -0.1286 | -0.1268 | 0.6773 | 0.6768 | 0.59 | 0.56 |
| partial, together, convective | 20/75 | +0.5262 | +0.5241 | 0.6787 | 0.6768 | 0.63 | 0.39 |
| partial, B first, convective | none |  |  | 0.6713 | 0.6768 | 0.08 | 0.14 |
| partial, B first, convective | 60/0 | +0.7771 | +0.7803 | 0.6713 | 0.6768 | 0.02 | 0.14 |
| partial, B first, convective | 105/0 | +0.4613 | +0.4621 | 0.6713 | 0.6768 | 0.01 | 0.14 |
| partial, B first, convective | 150/0 | -0.1230 | -0.1268 | 0.6713 | 0.6768 | 0.05 | 0.14 |
| partial, B first, convective | 20/75 | +0.5152 | +0.5241 | 0.6713 | 0.6768 | 0.73 | 0.14 |
| singlet, A first, spin_current | none |  |  | 0.5109 | 0.5000 | 0.98 | 0.09 |
| singlet, A first, spin_current | 60/0 | -1.0000 | -1.0000 | 0.5035 | 0.5000 | 0.43 | 0.21 |
| singlet, A first, spin_current | 105/0 | -0.7064 | -0.7071 | 0.5015 | 0.5000 | 0.66 | 0.33 |
| singlet, A first, spin_current | 150/0 | -0.0078 | +0.0000 | 0.5014 | 0.5000 | 0.75 | 0.44 |
| singlet, A first, spin_current | 20/75 | -0.5416 | -0.5465 | 0.5055 | 0.5000 | 0.87 | 0.36 |
| singlet, together, spin_current | none |  |  | 0.5015 | 0.5000 | 0.96 | 0.24 |
| singlet, together, spin_current | 60/0 | -1.0000 | -1.0000 | 0.4983 | 0.5000 | 0.97 | 0.23 |
| singlet, together, spin_current | 105/0 | -0.7024 | -0.7071 | 0.5024 | 0.5000 | 0.44 | 0.24 |
| singlet, together, spin_current | 150/0 | +0.0034 | +0.0000 | 0.5025 | 0.5000 | 0.62 | 0.22 |
| singlet, together, spin_current | 20/75 | -0.5482 | -0.5465 | 0.5007 | 0.5000 | 0.21 | 0.18 |

Наименьшее p × число тестов: распределения 0.70 (из 80), Боб при разных Алисах 8.34 (из 80).
Наибольшие отклонения в σ: E against QM 3.08, P(B=+) against QM 2.33, flip fraction against closed form 1.31, P(B=+) against closed form 2.47.
CHSH: convective 2.8230 ± 0.0071, local 0.0095 ± 0.0100.

Те же пары, другая ось Алисы (синглет, Алиса первой): сколько исходов Боба меняется

| Алиса | − → + | + → − | доля | формула |
|---|---|---|---|---|
| none → 60/0 | 10049 | 9933 | 0.4995 |  |
| none → 105/0 | 7050 | 7002 | 0.3513 |  |
| none → 150/0 | 0 | 0 | 0.0000 |  |
| none → 20/75 | 5494 | 5489 | 0.2746 |  |
| 60/0 → 105/0 | 6374 | 6442 | 0.3204 | 0.3232 |
| 60/0 → 150/0 | 9933 | 10049 | 0.4995 | 0.5000 |
| 60/0 → 20/75 | 7894 | 8005 | 0.3975 | 0.3994 |
| 105/0 → 150/0 | 7002 | 7050 | 0.3513 | 0.3536 |
| 105/0 → 20/75 | 7537 | 7580 | 0.3779 | 0.3811 |
| 150/0 → 20/75 | 5494 | 5489 | 0.2746 | 0.2733 |

## Неравновесие: P(B=+) при разных действиях Алисы

Во второй строке ячейки — формула.

| Ансамбль | none | 60/0 | 105/0 | 150/0 | 20/75 |
|---|---|---|---|---|---|
| singlet, A first, convective; сдвиг B 0.10 | 0.5395<br>0.5398 | 0.5004<br>0.5000 | 0.5213<br>0.5229 | 0.5395<br>0.5398 | 0.5321<br>0.5301 |
| singlet, A first, convective; сдвиг B 0.25 | 0.6019<br>0.5987 | 0.5034<br>0.5000 | 0.5574<br>0.5574 | 0.6019<br>0.5987 | 0.5786<br>0.5750 |
| singlet, A first, convective; сдвиг B 0.50 | 0.6916<br>0.6915 | 0.4964<br>0.5000 | 0.6159<br>0.6151 | 0.6916<br>0.6915 | 0.6480<br>0.6479 |
| singlet, A first, convective; сдвиг B 1.00 | 0.8408<br>0.8413 | 0.5005<br>0.5000 | 0.7319<br>0.7296 | 0.8408<br>0.8413 | 0.7782<br>0.7794 |
| singlet, A first, convective; сдвиг A 0.50 | 0.5013<br>0.5000 | 0.3100<br>0.3085 | 0.4040<br>0.4023 | 0.5013<br>0.5000 | 0.4418<br>0.4412 |
| singlet, A first, convective; ширина × 0.5 | 0.5046<br>0.5000 | 0.5010<br>0.5000 | 0.5031<br>0.5000 | 0.5046<br>0.5000 | 0.5033<br>0.5000 |
| partial, A first, convective; сдвиг B 0.50 | 0.8284<br>0.8311 | 0.7615<br>0.7622 | 0.7935<br>0.7928 | 0.8273<br>0.8296 | 0.8059<br>0.8108 |
| singlet, together, convective; сдвиг B 0.50 | 0.6929 | 0.6383 | 0.6700 | 0.6929 | 0.6822 |

Информация одного исхода Боба о выборе Алисы «нет магнита / вдоль оси Боба»: сдвиг 0.1 → 0.0011 бит, сдвиг 0.25 → 0.0071 бит, сдвиг 0.5 → 0.0277 бит, сдвиг 1 → 0.0987 бит.

## Канал отключён

| Случай | изменившихся исходов Боба (все пары вариантов) | наибольший сдвиг x_B |
|---|---|---|
| singlet, B first, convective; сдвиг B 0.50 | 0 | 7.5e-08 |
| singlet, A first, local; сдвиг B 0.50 | 0 | 8.9e-13 |
| product, A first, convective; сдвиг B 0.50 | 0 | 2.4e-13 |
| singlet, A first, local; равновесие | 0 | 5.9e-13 |

## Два закона ведения на одних и тех же парах

| Ансамбль | Алиса | P(B=+) обычный | P(B=+) со спиновым током | пар с другим исходом | у Боба − → + | + → − |
|---|---|---|---|---|---|---|
| сдвиг B 0.00 | none | 0.5009 | 0.5009 | 0.0000 | 0 | 0 |
| сдвиг B 0.00 | 60/0 | 0.5003 | 0.5003 | 0.0000 | 0 | 0 |
| сдвиг B 0.00 | 105/0 | 0.4994 | 0.4995 | 0.1241 | 621 | 620 |
| сдвиг B 0.00 | 150/0 | 0.5009 | 0.4998 | 0.3243 | 1616 | 1627 |
| сдвиг B 0.00 | 20/75 | 0.5003 | 0.4990 | 0.1839 | 913 | 926 |
| сдвиг B 0.50 | none | 0.6886 | 0.6886 | 0.0000 | 0 | 0 |
| сдвиг B 0.50 | 60/0 | 0.5035 | 0.5035 | 0.0000 | 0 | 0 |
| сдвиг B 0.50 | 105/0 | 0.6159 | 0.5885 | 0.1224 | 475 | 749 |
| сдвиг B 0.50 | 150/0 | 0.6886 | 0.5949 | 0.3203 | 1133 | 2070 |
| сдвиг B 0.50 | 20/75 | 0.6441 | 0.5930 | 0.1859 | 674 | 1185 |

## Релаксация (16 мод в ящике)

| Начало | фазы | шаг | H по времени 0…2π | постоянная времени | вышло за стенки |
|---|---|---|---|---|---|
| ground state | 0 | 1/1 | 0.988, 0.745, 0.604, 0.490, 0.430, 0.347, 0.307, 0.265, 0.220 | 4.36 | 1 |
| ground state | 1 | 1/1 | 0.881, 0.729, 0.627, 0.580, 0.516, 0.438, 0.441, 0.351, 0.285 | 6.13 | 1 |
| ground state | 2 | 1/1 | 0.858, 0.606, 0.466, 0.422, 0.347, 0.286, 0.214, 0.195, 0.154 | 3.86 | 0 |
| equilibrium | 0 | 1/1 | 0.002, 0.002, 0.002, 0.001, 0.002, 0.002, 0.002, 0.001, 0.002 | None | 0 |
| ground state | 0 | 1/2 | 0.988, 0.738, 0.602, 0.489, 0.429, 0.348, 0.305, 0.264, 0.224 | 4.4 | 1 |

Средняя постоянная времени 4.78; опубликовано ≈ 4 (Valentini, Westman 2005, другие фазы). Уровень шума выборки 0.0128.

![de Broglie-Bohm](bohm.png)
