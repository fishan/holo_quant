# QHKC-sim v3, этап C5: таблицы прогона

Коммит `1220495f0a8cbaf83119fcc35013b08ed9416171`, 16 с.

## Предсказания

| | Предсказание | Итог |
|---|---|---|
| N1 | time step: the midpoint rule of qhkc_sim converges with order 2 (log-log slope 2 +- 0.05 over the last three halvings) for cosine and gaussian detuned pulses with dissipation | выполнено |
| N2 | integrators against a 40-digit exponential after 10 time units: expm <= 1e-12, krylov <= 1e-11, DOP853 error decreases monotonically with rtol and is <= 1e-9 at rtol 1e-11, QuTiP <= 1e-6 at its stage-B settings | выполнено |
| N3 | truncation: with m initial photons and the full coupling the error decreases monotonically with n_max - m and is <= 1e-6 at n_max = m + 10 for every m | выполнено |
| N4 | number of bath modes: the closed discretised Lorentzian bath converges to the pseudomode, monotonically from 20 modes on, error <= 0.03 at 320 modes (limited by the frequency window) | выполнено |
| N5 | long evolution: after 100000 steps the trace drift is <= 1e-9, the smallest eigenvalue >= -1e-12, and the closed state agrees with the direct solution within 1e-9 | **НЕ выполнено** |
| N6 | dimension: for random GKSL generators up to D = 24 the propagator stays CPTP (Choi eigenvalue >= -1e-11 D, trace condition <= 1e-11) and expm agrees with DOP853 within 1e-9 | выполнено |
| N7 | density-matrix and state-vector evolution agree within 1e-11 up to 10 qubits (reduced states) | выполнено |
| N8 | order of operations: simultaneous operations on different parties commute (<= 1e-14); on the same party the simulator applies them in list order (<= 1e-14 against explicit products) and the other order differs (> 1e-2) | выполнено |
| N9 | false signals: with qhkc_sim's exponential propagators Alice's local action does not move rho_B beyond 1e-13 even with a grossly insufficient step; with an adaptive ODE solver a spurious dependence appears, bounded by 100 rtol | выполнено |

## Шаг по времени (правило середины)

| импульс | h = 0.1 | h = 0.05 | h = 0.025 | h = 0.0125 | h = 0.00625 | h = 0.003125 | порядок |
|---|---|---|---|---|---|---|---|
| cosine | 1.1e-03 | 2.8e-04 | 7.0e-05 | 1.7e-05 | 4.4e-06 | 1.1e-06 | 2.000 |
| gaussian | 1.5e-03 | 3.9e-04 | 9.6e-05 | 2.4e-05 | 6.0e-06 | 1.5e-06 | 2.000 |

## Интеграторы против 40-значного результата, t = 10

| Метод | ошибка |
|---|---|
| expm (умолчание) | 1.1e-15 |
| krylov | 2.1e-15 |
| DOP853, rtol 0.001 | 3.5e-04 |
| DOP853, rtol 1e-05 | 3.6e-06 |
| DOP853, rtol 1e-07 | 3.3e-08 |
| DOP853, rtol 1e-09 | 3.1e-10 |
| DOP853, rtol 1e-11 | 3.0e-12 |
| QuTiP mesolve (настройки этапа B) | 7.4e-10 |

Квантовые траектории: N = 250: 1.9e-02, N = 1000: 2.2e-02, N = 4000: 6.7e-03, N = 16000: 3.2e-03, N = 64000: 1.7e-03.

## Обрезка моды: ошибка ρ_B

| фотонов в начале m | n_max = m + 1 | n_max = m + 2 | n_max = m + 3 | n_max = m + 4 | n_max = m + 6 | n_max = m + 8 | n_max = m + 10 |
|---|---|---|---|---|---|---|---|
| 0 | 2.4e-01 | 3.0e-02 | 2.9e-03 | 3.1e-04 | 1.7e-06 | 9.8e-09 | 5.3e-11 |
| 1 | 1.5e-01 | 2.5e-02 | 3.7e-03 | 4.1e-04 | 8.2e-06 | 6.3e-08 | 5.3e-10 |
| 2 | 1.4e-01 | 2.5e-02 | 5.7e-03 | 1.2e-03 | 2.9e-05 | 3.3e-07 | 2.6e-09 |
| 4 | 1.5e-01 | 5.2e-02 | 1.7e-02 | 4.1e-03 | 1.6e-04 | 2.5e-06 | 2.2e-08 |
| 8 | 1.4e-01 | 8.0e-02 | 2.8e-02 | 9.7e-03 | 6.2e-04 | 1.6e-05 | 2.1e-07 |

## Число мод дискретной бани

| 10 | 20 | 40 | 80 | 160 | 320 |
|---|---|---|---|---|---|
| 9.8e-01 | 9.4e-01 | 1.1e-01 | 6.8e-03 | 2.0e-05 | 1.9e-05 |

## Долгая эволюция (последняя точка)

| система | шагов | дрейф следа | эрмитовость | min собственное | ошибка |
|---|---|---|---|---|---|
| closed | 100000 | 2.7e-12 | 1.0e-12 | -1.2e-12 | 2.1e-12 |
| open | 100000 | 7.9e-13 | 2.4e-13 | 7.0e-02 | — |

## Размерность

| D | expm против ОДУ | min собств. Чоя | сохранение следа | expm, с |
|---|---|---|---|---|
| 2 | 3.6e-14 | 8.1e-02 | 1.1e-16 | 0.00 |
| 4 | 3.0e-14 | 7.2e-03 | 3.3e-16 | 0.00 |
| 8 | 3.8e-14 | 2.8e-04 | 7.0e-16 | 0.00 |
| 16 | 2.6e-14 | 8.9e-06 | 1.1e-15 | 0.15 |
| 24 | 1.3e-14 | 1.4e-06 | 1.7e-15 | 1.14 |

Матрица плотности против вектора состояния: 2 кубитов 2.0e-16, 4 кубитов 5.6e-16, 6 кубитов 1.4e-15, 8 кубитов 1.1e-15, 10 кубитов 2.1e-15.

Порядок операций: parties_swapped = 6.2e-17, list_order_vs_explicit = 2.8e-17, other_order = 6.6e-02.

## Ложный сигнал от плохой численной схемы (точное значение 0)

| Схема | ложное изменение ρ_B | ошибка ρ_AB той же схемы |
|---|---|---|
| expm, шаг 0.2 | 6.7e-16 | 1.2e-02 |
| expm, шаг 0.05 | 9.3e-16 | 8.0e-04 |
| ОДУ, rtol 0.001 | 9.6e-04 | 1.0e-03 |
| ОДУ, rtol 1e-05 | 6.1e-05 | 3.2e-05 |
| ОДУ, rtol 1e-07 | 3.7e-07 | 4.2e-07 |
| ОДУ, rtol 1e-09 | 4.6e-09 | 8.1e-08 |

![time](convergence_time.png)

![space](convergence_space.png)
