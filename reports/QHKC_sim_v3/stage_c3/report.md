# QHKC-sim v3, этап C3: таблицы прогона

Коммит `1e62cd6557400ff223bc3ce7b90947c02f3f2422`, 24 с.

## Предсказания

| | Предсказание | Итог |
|---|---|---|
| O1 | pure dephasing: the coherence simulated by qhkc_sim mode by mode (position coupling, no rotating-wave approximation, thermal modes) equals the exact discrete-bath formula within tol_modes and the continuum integral within tol_continuum, for ohmic and super-ohmic baths at zero and finite temperature | выполнено |
| O2 | at zero temperature the ohmic bath (s = 1) gives no information backflow (BLP <= 1e-6) and the super-ohmic bath (s = 3) does (BLP > 1e-3) | выполнено |
| O3 | a damped mode with the full coupling X(a + a^+) in qhkc_sim reproduces HEOM (QuTiP) for the same bath correlation function within tol, for weak and strong coupling | выполнено |
| O4 | the error of the rotating-wave approximation grows with the coupling: max |delta rho| < 0.05 at g = 0.05 and > 0.1 at g = 0.5 | выполнено |
| O5 | the exact memory-kernel (Volterra) solution of the damped Jaynes-Cummings model equals the pseudomode of qhkc_sim within tol; BLP is zero (<= 1e-6) in weak coupling and > 0.1 in strong coupling; the intermediate maps lose complete positivity exactly when the trace distance grows | выполнено |
| O6 | Ising spin bath of N spins: coherence equals prod cos(2 g_k t) within tol; for the flip-flop bath Alice's unitary or measurement leaves rho_B unchanged within tol while the joint state changes | выполнено |
| O7 | Bob's state depends on Alice's action (trace distance > min_differ) for: exchange coupling, shared mode, chain through one or two modes, collective decay; it does not (<= tol_equal) for: independent baths, private pseudomodes, private spin bath, collective pure dephasing. Collective dephasing is a common environment that changes the joint state without carrying a signal | выполнено |
| O8 | through a chain of L intermediate modes Bob's population starts as t^(2(L+1)) (log-log slope within tol_slope): the influence has to travel through the medium | выполнено |

## Чистая дефазировка (точная модель)

| s | T | наибольшее n_max | против дискретной формулы | против интеграла | BLP |
|---|---|---|---|---|---|
| 1 | 0.5 | 278 | 3.3e-12 | 5.9e-04 | 0.0000 |
| 3 | 0.5 | 278 | 9.6e-13 | 1.5e-05 | 0.0000 |
| 1 | 0 | 12 | 1.4e-13 | 1.7e-03 | 0.0000 |
| 3 | 0 | 12 | 3.2e-14 | 1.5e-05 | 0.0104 |

## Затухающая мода против HEOM (max |Δρ|)

| g/ω₀ | полная связь | то же, n_max − 2 | вращающаяся волна | сходимость HEOM по глубине |
|---|---|---|---|---|
| 0.05 | 1.9e-08 | 1.9e-08 | 5.9e-03 | 1.7e-09 |
| 0.2 | 3.0e-10 | 3.0e-10 | 4.8e-02 | 4.9e-11 |
| 0.5 | 7.7e-11 | 7.8e-11 | 1.8e-01 | 1.9e-11 |

## Ядро памяти

| γ₀/λ | населённость | когерентность | BLP | шагов: CP-делимость согласна с BLP |
|---|---|---|---|---|
| 0.2 | 5.4e-15 | 8.3e-15 | 0.0000 | 160 из 160 |
| 5 | 2.0e-14 | 3.5e-14 | 0.5175 | 142 из 142 |

## Спиновые бани Боба

| N | против формулы | BLP когерентности | возвраты населённости | max D(ρ_B) от Алисы | min D(ρ_AB) |
|---|---|---|---|---|---|
| 1 | 7.2e-15 | 5.591 | 0.451 | 3.2e-16 | 0.50 |
| 2 | 2.4e-15 | 2.838 | 0.303 | 3.6e-16 | 0.50 |
| 4 | 1.7e-15 | 1.265 | 0.326 | 3.1e-16 | 0.50 |
| 6 | 1.2e-15 | 0.438 | 0.348 | 3.5e-16 | 0.50 |
| 8 | 1.6e-15 | 0.236 | 0.325 | 3.9e-16 | 0.50 |

## Кто с кем взаимодействует и что меняет Алиса

Действия: переворот X и измерение Z. Наибольшее по времени.

| Модель | Связи | D(ρ_AB): X | D(ρ_AB): изм. | ΔI(A:B) | ρ_B при известном исходе | D(ρ_B): X | D(ρ_B): изм. | информация Боба (Холево), бит |
|---|---|---|---|---|---|---|---|---|
| independent Markov baths | A–bath_A; B–bath_B | 1.00 | 0.35 | 0.60 | 0.85 | 2.1e-13 | 3.7e-14 | 1.1e-16 |
| private pseudomodes (1 + 1) | A–MA–bath_A; B–MB–bath_B | 1.00 | 0.35 | 0.60 | 0.85 | 3.0e-12 | 2.3e-14 | 1.1e-16 |
| private pseudomodes of Bob (3) | B–M1, B–M2, B–M3 (private); A alone | 1.00 | 0.35 | 0.60 | 0.85 | 5.6e-17 | 3.4e-13 | 1.1e-16 |
| private spin bath of Bob (3) | B–E1, B–E2, B–E3; A alone | 1.00 | 0.35 | 0.60 | 0.85 | 1.2e-16 | 3.2e-11 | 1.1e-16 |
| collective pure dephasing | A and B – one bath, L = Z_A + Z_B | 1.00 | 0.35 | 0.60 | 0.85 | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| collective decay | A and B – one bath, L = s_A + s_B | 1.00 | 0.35 | 0.60 | 0.85 | 6.5e-02 | 4.9e-13 | 2.5e-02 |
| exchange coupling | A–B directly | 1.00 | 0.35 | 0.60 | 0.85 | 3.0e-01 | 7.6e-13 | 1.0e-01 |
| shared mode | A–M–B | 1.00 | 0.35 | 0.60 | 0.85 | 5.3e-01 | 1.7e-14 | 2.4e-01 |
| chain through 2 modes | A–M1–M2–B | 1.00 | 0.35 | 0.60 | 0.85 | 5.6e-01 | 2.2e-14 | 2.6e-01 |

## Цепочка из L промежуточных мод

| L | наклон log D(ρ_B) по log t | ожидание 2(L+1) |
|---|---|---|
| 0 | 1.996 | 2 |
| 1 | 3.996 | 4 |
| 2 | 5.997 | 6 |
| 3 | 7.996 | 8 |

![open systems](open_systems.png)
