# QHKC-sim v3, этап C4: таблицы прогона

Коммит `191406c2c00c2887c517ee46569483d3f3f12188`, 103 с.

## Предсказания

| | Предсказание | Итог |
|---|---|---|
| M1 | certificate for ANY number of slots: for every local strategy of Alice (random unitaries, channels, instruments, feed-forward through her own quantum register, pulses, monitoring) each segment map T satisfies Tr_A T = L Tr_A with one and the same map L of Bob and his environment, residual <= tol | выполнено |
| M2 | explicitly: the process tensors of Bob for K = 1..5 differ between Alice's strategies by a trace distance <= tol, and for K = 6 by a Hilbert-Schmidt distance <= tol | выполнено |
| M3 | random sequences of Bob's interventions (channels and instrument branches, up to K = 20) give the same outputs for all strategies of Alice within tol | выполнено |
| M4 | the direct tensor contraction used here equals the SWAP construction of qhkc_sim (DilatedProcess.choi) within 1e-12 for K <= 3 | выполнено |
| M5 | positive control, A-B exchange coupling J: the certificate residual and the process distance grow linearly with J and exceed 10 tol at J = 1e-8 for every K >= 1; the distance does not decrease with K | выполнено |
| M6 | hidden-correlation control: a signal carried only by the parity of K successive outputs is invisible (<= tol) to every proper subset of Bob's times, including all single times, and fully visible (distance 1) to all K together | выполнено |
| M7 | memory representation: with an undriven qubit and a vacuum mode the process tensor for K slots is exact at n_max = K (change to K + 1 <= 1e-12) and not at n_max = K - 1 (> 1e-9) | выполнено |

## Сертификат для любого числа слотов

| Стратегия Алисы на отрезке | регистр | невязка Tr_A T = Λ Tr_A | Λ против бездействия |
|---|---|---|---|
| idle | да | 4.5e-16 | 0.0e+00 |
| flip | да | 4.4e-16 | 2.2e-16 |
| measure and reset | да | 3.5e-16 | 3.3e-16 |
| pulse | да | 6.9e-16 | 5.6e-16 |
| monitoring | да | 6.7e-16 | 4.4e-16 |
| random unitary 0 | да | 5.6e-16 | 3.5e-16 |
| random channel 1 | да | 5.6e-16 | 5.6e-16 |
| random instrument 2 | да | 4.5e-16 | 3.3e-16 |
| random unitary 3 | да | 5.6e-16 | 2.3e-16 |
| random channel 4 | да | 4.6e-16 | 4.4e-16 |
| random instrument 5 | да | 5.6e-16 | 3.6e-16 |
| random unitary 6 | да | 7.8e-16 | 4.4e-16 |
| random channel 7 | да | 5.6e-16 | 4.4e-16 |
| random instrument 8 | да | 4.4e-16 | 4.5e-16 |
| random unitary 9 | да | 6.7e-16 | 3.4e-16 |
| random channel 10 | да | 4.4e-16 | 3.4e-16 |
| random instrument 11 | да | 5.6e-16 | 4.4e-16 |
| feed-forward through the register | да | 6.7e-16 | 3.3e-16 |
| idle | нет | 5.0e-16 | 0.0e+00 |
| flip | нет | 4.4e-16 | 4.5e-16 |
| measure and reset | нет | 3.1e-16 | 6.1e-16 |
| pulse | нет | 1.4e-15 | 8.9e-16 |
| monitoring | нет | 1.0e-15 | 7.8e-16 |
| random unitary 0 | нет | 1.0e-15 | 7.8e-16 |
| random channel 1 | нет | 5.6e-16 | 6.7e-16 |
| random instrument 2 | нет | 5.6e-16 | 6.7e-16 |
| random unitary 3 | нет | 7.4e-16 | 6.7e-16 |
| random channel 4 | нет | 3.4e-16 | 1.2e-15 |
| random instrument 5 | нет | 4.4e-16 | 5.6e-16 |
| random unitary 6 | нет | 4.4e-16 | 1.1e-15 |
| random channel 7 | нет | 4.4e-16 | 6.7e-16 |
| random instrument 8 | нет | 5.6e-16 | 8.9e-16 |
| random unitary 9 | нет | 6.2e-16 | 6.7e-16 |
| random channel 10 | нет | 3.3e-16 | 5.6e-16 |
| random instrument 11 | нет | 5.6e-16 | 8.9e-16 |

Со связью A–B: J = 1e-08 → 4.5e-09, J = 1e-06 → 4.5e-07, J = 0.0001 → 4.5e-05, J = 0.01 → 4.5e-03, J = 0.5 → 2.2e-01.

## Процесс-тензор Боба: Алиса действует против «ничего не делает»

| K | J | перевороты на каждом отрезке | смешанная стратегия |
|---|---|---|---|
| 1 | 0 | 2.9e-16 | 4.0e-16 |
| 2 | 0 | 6.8e-16 | 8.7e-16 |
| 3 | 0 | 1.2e-15 | 1.3e-15 |
| 4 | 0 | 1.6e-15 | 1.9e-15 |
| 5 | 0 | 2.2e-15 | 2.6e-15 |
| 6 | 0 | 3.3e-16 (норма Г.–Ш.) | 4.3e-16 (норма Г.–Ш.) |
| 1 | 1e-08 | 1.7e-09 | 1.8e-09 |
| 2 | 1e-08 | 2.2e-09 | 3.1e-09 |
| 3 | 1e-08 | 3.1e-09 | 4.1e-09 |
| 4 | 1e-08 | 3.5e-09 | 4.6e-09 |
| 1 | 1e-06 | 1.7e-07 | 1.8e-07 |
| 2 | 1e-06 | 2.2e-07 | 3.1e-07 |
| 3 | 1e-06 | 3.1e-07 | 4.1e-07 |
| 4 | 1e-06 | 3.5e-07 | 4.6e-07 |
| 1 | 0.0001 | 1.7e-05 | 1.8e-05 |
| 2 | 0.0001 | 2.2e-05 | 3.1e-05 |
| 3 | 0.0001 | 3.1e-05 | 4.1e-05 |
| 4 | 0.0001 | 3.5e-05 | 4.6e-05 |
| 1 | 0.01 | 1.7e-03 | 1.8e-03 |
| 2 | 0.01 | 2.2e-03 | 3.1e-03 |
| 3 | 0.01 | 3.1e-03 | 4.1e-03 |
| 4 | 0.01 | 3.5e-03 | 4.6e-03 |
| 1 | 0.5 | 8.8e-02 | 9.0e-02 |
| 2 | 0.5 | 1.2e-01 | 1.6e-01 |
| 3 | 0.5 | 1.6e-01 | 2.0e-01 |
| 4 | 0.5 | 1.8e-01 | 2.3e-01 |

Против SWAP-построения `qhkc_sim`: K = 3: 5.8e-17, K = 2: 1.9e-16, K = 1: 1.1e-16.

## Длинные последовательности вмешательств Боба

| K | последовательностей | max различие | разброс выходов |
|---|---|---|---|
| 6 | 60 | 1.8e-15 | 0.07 |
| 12 | 60 | 4.4e-15 | 0.09 |
| 20 | 60 | 4.4e-15 | 0.07 |

## Контроль: сигнал только в чётности K выходов

| Сколько моментов смотреть вместе | наибольшее расстояние |
|---|---|
| 1 | 0 |
| 2 | 0 |
| 3 | 0 |
| 4 | 1 |

## Представление памяти: расстояние до точного процесса и память, бит

| K | n = 1 | n = 2 | n = 3 | n = 4 | n = 5 | n = 6 |
|---|---|---|---|---|---|---|
| 1 | 0.0e+00 / -0.0000 | 0.0e+00 / -0.0000 |  |  |  |  |
| 2 | 1.1e-01 / 0.4744 | 3.1e-16 / 0.3273 | 0.0e+00 / 0.3273 |  |  |  |
| 3 | 2.1e-01 / 0.9511 | 1.3e-02 / 0.7158 | 6.1e-18 / 0.7037 | 0.0e+00 / 0.7037 |  |  |
| 4 | 2.8e-01 / 1.4267 | 3.0e-02 / 1.1140 | 5.1e-04 / 1.0913 | 4.2e-16 / 1.0912 | 0.0e+00 / 1.0912 |  |
| 5 | 3.4e-01 / 1.9022 | 4.9e-02 / 1.5139 | 1.7e-03 / 1.4816 | 6.1e-06 / 1.4813 | 2.2e-16 / 1.4813 | 0.0e+00 / 1.4813 |

## Одна эффективная мода вместо двух (измерение, без критерия)

Ошибка одномоментной амплитуды 0.185; расстояние процессов: K = 1: 0.025, K = 2: 0.045, K = 3: 0.154.

![multi-time](multi_time.png)
