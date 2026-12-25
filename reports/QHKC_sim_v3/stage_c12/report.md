# QHKC-sim v3, этапы C1–C2: таблицы прогона

Коммит `cddb65a122c6fc5da5330d5132e6dbac941d28bf`, 19 с.

## Предсказания

| | Предсказание | Итог |
|---|---|---|
| C1a | states: hermiticity, trace, positivity and all partial traces (against the defining property on a full operator basis and against the Gram-matrix form) hold within tol for every random state | выполнено |
| C1b | channels: library channels equal their closed-form action, every channel is CPTP by its Choi matrix, all representation round trips, compositions and local embeddings agree within tol; non-CP (transpose) and non-TP maps are rejected | выполнено |
| C1c | measurements: for every instrument the outcome average equals the non-selective channel, the probabilities equal Tr(E rho), a Naimark dilation reproduces every POVM, projective measurements are repeatable, sequential laws equal Tr of the ordered product, all within tol | выполнено |
| C1d | the conditional state of Bob differs from his unconditional state (trace distance > 0.1 for a pure entangled pair) while the outcome average restores it within tol, for every projective basis tested | выполнено |
| C2a | no-signalling series: for every initial state and every sequence of local non-selective operations of Alice (with local dynamics in between) the trace distance of Bob's state to the run without her operations is at most bound_factor * eps * D * (number of maps) | выполнено |
| C2b | recomputed with 50 digits and exactly complete Kraus sets, the same distances fall below 1e-40, i.e. the float64 residues are rounding, not physics | выполнено |
| C2c | the same sequences do change the joint state and (selectively) steer Bob's conditional states: median joint distance > 0.1 and median maximal conditional distance > 0.05 among the entangled initial states | выполнено |
| C2d | positive controls (A-B Hamiltonian coupling, shared mode, classical channel, artificial signalling map): the median distance grows linearly with the strength (log-log slope 1 +- 0.05 between 1e-10 and 1e-4) and is above the bound of C2a for every test at strength >= 1e-8 | выполнено |

## Матрицы плотности: наибольшая погрешность

| Проверка | max |
|---|---|
| hermiticity | 6.2e-17 |
| trace | 4.4e-16 |
| negativity of spectrum | 2.8e-16 |
| partial trace vs Gram form | 1.1e-15 |
| Tr[(X x I) rho] = Tr[X rho_red] | 2.2e-16 |
| reordering of subsystems | 1.1e-16 |
| order of partial traces | 1.1e-16 |

## Каналы: наибольшая погрешность

| Проверка | max |
|---|---|
| library channel vs closed form | 2.2e-16 |
| Choi: negativity | 6.8e-16 |
| Choi: Tr_out J = I | 8.9e-16 |
| superoperator vs Kraus | 9.2e-16 |
| Choi action vs Kraus | 6.3e-16 |
| round trip Kraus -> Choi / superoperator -> Kraus | 2.1e-15 |
| composition S(BA) = S(B) S(A) | 2.2e-16 |
| associativity | 3.4e-16 |
| local channel on a composite system | 7.1e-17 |
| disjoint local channels commute | 1.1e-16 |
| tensor product of channels | 1.1e-16 |

## Измерения: наибольшая погрешность

| Проверка | max |
|---|---|
| completeness | 6.7e-16 |
| Naimark isometry | 4.4e-16 |
| POVM vs Naimark dilation | 2.2e-16 |
| probabilities sum to 1 | 1.3e-15 |
| outcome average = non-selective channel | 1.1e-16 |
| outcome average leaves the other party alone | 4.4e-16 |
| sequential law | 3.9e-16 |
| repeatability of projective measurements | 1.1e-16 |
| average of Bob's conditional states = rho_B | 1.1e-16 |

Заведомо неверных карт отвергнуто: 4 из 4. Расстояние условного состояния Боба до безусловного: 0.354…0.854.

## Серия no-signalling

| Величина | Значение |
|---|---|
| tests | 1.2e+03 |
| max_d_bob | 1.08e-15 |
| max_ratio_to_bound | 0.0313 |
| median_joint_entangled | 0.543 |
| median_steering_entangled | 0.252 |
| highprec_tests | 48 |
| highprec_max | 5.68e-51 |
| float64_max_same_tests | 7.49e-16 |

| Пространство | тестов | max D(ρ_B) | медиана D(ρ_AB) |
|---|---|---|---|
| A:2⊗A2:2⊗B:2 | 247 | 7.8e-16 | 0.54 |
| A:2⊗B:2 | 242 | 1.1e-15 | 0.45 |
| A:2⊗B:2⊗EB:2 | 244 | 6.9e-16 | 0.45 |
| A:2⊗B:3 | 234 | 7.5e-16 | 0.44 |
| A:3⊗B:3 | 233 | 6.7e-16 | 0.53 |

## Положительные контроли: медиана D(ρ_B)

| Связь | 1e-12 | 1e-10 | 1e-08 | 1e-06 | 0.0001 | 0.01 | 1 | наклон |
|---|---|---|---|---|---|---|---|---|
| coupling | 3.7e-13 | 3.7e-11 | 3.7e-09 | 3.7e-07 | 3.7e-05 | 3.7e-03 | 3.5e-01 | 1.000 |
| shared_mode | 5.8e-13 | 5.8e-11 | 5.8e-09 | 5.8e-07 | 5.8e-05 | 5.8e-03 | 2.6e-01 | 1.000 |
| classical | 3.0e-13 | 3.0e-11 | 3.0e-09 | 3.0e-07 | 3.0e-05 | 3.0e-03 | 3.0e-01 | 1.000 |
| artificial | 4.4e-13 | 4.4e-11 | 4.4e-09 | 4.4e-07 | 4.4e-05 | 4.4e-03 | 4.4e-01 | 1.000 |

![no-signalling](no_signalling.png)
