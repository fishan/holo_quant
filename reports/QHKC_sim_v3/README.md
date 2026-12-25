# QHKC-sim v3: отчёты прогонов

| Каталог | Что проверялось | Предсказаний выполнено | Документ |
|---|---|---|---|
| `stage_b` | три независимых движка, 74 сценария | 7 из 7 | [INDEPENDENT_IMPLEMENTATION](../../docs/qhkc_sim_v3/INDEPENDENT_IMPLEMENTATION.md) |
| `stage_c12` | состояния, каналы, измерения, серия no-signalling | 8 из 8 | [NUMERICAL_VALIDATION](../../docs/qhkc_sim_v3/NUMERICAL_VALIDATION.md) |
| `stage_c3` | открытые системы | 8 из 8 | [OPEN_SYSTEMS_REPORT](../../docs/qhkc_sim_v3/OPEN_SYSTEMS_REPORT.md) |
| `stage_c4` | многовременная динамика Боба | 7 из 7 | [MULTI_TIME_DYNAMICS](../../docs/qhkc_sim_v3/MULTI_TIME_DYNAMICS.md) |
| `stage_c5` | сходимость | 8 из 9 (N5 нет) | [NUMERICAL_VALIDATION](../../docs/qhkc_sim_v3/NUMERICAL_VALIDATION.md) |
| `stage_c_exp` | опубликованные эксперименты | 5 из 9 (X4, X6, X7, X9 нет) | [EXPERIMENTAL_VALIDATION](../../docs/qhkc_sim_v3/EXPERIMENTAL_VALIDATION.md) |
| `stage_d` | модель де Бройля–Бома, пара в опыте Штерна–Герлаха | 8 из 8 | [PHYSICS_MODEL_AUDIT](../../docs/qhkc_sim_v3/PHYSICS_MODEL_AUDIT.md) |
| `stage_e` | слой AxisManifold и стандартные методы на экспорте v3 | 8 из 8 (V7: преимущества нет) | [VECTRON_ANALYSIS](../../docs/qhkc_sim_v3/VECTRON_ANALYSIS.md) |

В каждом каталоге: `results.json` (числа, конфигурация, коммит), `report.md` (таблицы), рисунки, где нужны — `records.npz`.
Критерии закоммичены до прогонов и после них не менялись.

`stage_c_exp/report.md` построен из сохранённого `results.json` после исправления опечатки в печати таблиц.
`diagnostics_posthoc.txt` (в `stage_b`, `stage_c_exp` и `stage_e`) — анализ после прогона, на итоги предсказаний не влияет.
