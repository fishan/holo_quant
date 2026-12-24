# QHKC-sim v3, этап B: таблицы прогона

Коммит `c642ba9ab1139687953a8c011f2d2f4797000602`, 146 с. E0 — `qhkc_sim`, R1 — QuTiP, R2 — собственный движок (очищения, дилатация, ОДУ).

## Предсказания

| | Предсказание | Итог |
|---|---|---|
| B1 | every compared quantity, at every output time, for every pair among E0 (qhkc_sim), R1 (QuTiP), R2 (dilation), lies within its tolerance in all scenarios | выполнено |
| B2 | in every engine the outcome-averaged conditional states equal the unconditional reduced states within the linear tolerance of the scenario class | выполнено |
| B3 | the six analytic benchmarks hold in every engine (linear tolerance; sqrt of it for concurrence) | выполнено |
| B4 | multi-time process: direct outputs of E0, R1, R2 and the link-product predictions of E0 agree, and the process tensor of E0 equals the tomographic reconstruction of R2, within the ode tolerance | выполнено |
| B5 | in every engine, separately: where Alice's actions are local (expect = equal) Bob's reduced state, Bob's outcome law and Bob's process outputs coincide with the reference within the class tolerance; where a physical A-B link exists (expect = differ, category 2) the maximal trace distance of Bob's state exceeds differ_min | выполнено |
| B6 | quantum-jump averages agree with E0 within 6 standard errors + floor for every element | выполнено |
| B7 | sensitivity of the comparison: each deliberately corrupted scenario given to R2 is flagged against E0 run on the original | выполнено |

## Согласие движков (наибольшая разность линейных величин; отношение к допуску по всем величинам)

| Сценарий | кат. | D | класс | E0 vs R1 | E0 vs R2 | R1 vs R2 | худшее отношение | отказов |
|---|---|---|---|---|---|---|---|---|
| S01_preparation/ising_ideal | preparation | 4 | ode | 5.2e-10 | 5.3e-16 | 5.2e-10 | 5.2e-03 | 0 |
| S01_preparation/ising_fields | preparation | 4 | ode | 2.0e-09 | 1.3e-14 | 2.0e-09 | 2.0e-02 | 0 |
| S01_preparation/ising_noisy | preparation | 4 | ode | 6.6e-10 | 6.6e-15 | 6.6e-10 | 6.6e-03 | 0 |
| S01_preparation/gates_then_fields | preparation | 4 | ode | 9.8e-10 | 5.9e-15 | 9.8e-10 | 9.8e-03 | 0 |
| S02_alice_measurement/idle | 1 | 4 | ode | 6.9e-10 | 4.2e-15 | 6.9e-10 | 6.9e-03 | 0 |
| S02_alice_measurement/Z | 1 | 4 | ode | 2.4e-10 | 1.5e-15 | 2.4e-10 | 2.4e-03 | 0 |
| S02_alice_measurement/X | 1 | 4 | ode | 4.0e-10 | 2.0e-15 | 4.0e-10 | 4.0e-03 | 0 |
| S02_alice_measurement/Y | 1 | 4 | ode | 4.6e-10 | 2.0e-15 | 4.6e-10 | 4.6e-03 | 0 |
| S02_alice_measurement/oblique | 1 | 4 | ode | 3.0e-10 | 1.3e-15 | 3.0e-10 | 3.0e-03 | 0 |
| S03_alice_local_ops/idle | 1 | 4 | ode | 6.9e-10 | 4.2e-15 | 6.9e-10 | 6.9e-03 | 0 |
| S03_alice_local_ops/unitary | 1 | 4 | ode | 7.0e-10 | 3.6e-15 | 7.0e-10 | 7.0e-03 | 0 |
| S03_alice_local_ops/square_pulse_detuned | 1 | 4 | ode | 7.7e-10 | 1.0e-14 | 7.7e-10 | 7.7e-03 | 0 |
| S03_alice_local_ops/cosine_pulse | 1 | 4 | smooth | 1.2e-06 | 1.2e-06 | 1.8e-10 | 1.2e-01 | 0 |
| S03_alice_local_ops/channel_ad | 1 | 4 | ode | 4.9e-10 | 3.1e-15 | 4.9e-10 | 4.9e-03 | 0 |
| S03_alice_local_ops/sequence | 1 | 4 | ode | 3.5e-10 | 3.9e-15 | 3.5e-10 | 3.5e-03 | 0 |
| S04_bob_measurement/Z | local_bob | 4 | ode | 1.5e-10 | 1.8e-15 | 1.5e-10 | 1.5e-03 | 0 |
| S04_bob_measurement/X | local_bob | 4 | ode | 3.5e-10 | 1.6e-15 | 3.5e-10 | 3.5e-03 | 0 |
| S04_bob_measurement/Y | local_bob | 4 | ode | 3.3e-10 | 2.3e-15 | 3.3e-10 | 3.3e-03 | 0 |
| S04_bob_measurement/oblique | local_bob | 4 | ode | 1.5e-10 | 1.3e-15 | 1.5e-10 | 1.5e-03 | 0 |
| S04_bob_measurement/trine | local_bob | 4 | ode | 1.9e-10 | 1.3e-15 | 1.9e-10 | 1.9e-03 | 0 |
| S04_bob_measurement/sic | local_bob | 4 | ode | 1.7e-10 | 1.3e-15 | 1.7e-10 | 1.7e-03 | 0 |
| S04_bob_measurement/weak | local_bob | 4 | ode | 3.9e-10 | 2.5e-15 | 3.9e-10 | 3.9e-03 | 0 |
| S04_bob_measurement/alice_first | local_bob | 4 | ode | 1.1e-10 | 7.2e-16 | 1.1e-10 | 1.1e-03 | 0 |
| S05_sequential/alice_idle | 1 | 4 | ode | 2.9e-10 | 2.3e-15 | 2.9e-10 | 2.9e-03 | 0 |
| S05_sequential/full | 1 | 4 | ode | 5.1e-11 | 6.1e-16 | 5.1e-11 | 5.1e-04 | 0 |
| S05_sequential/alice_idle_T1 | 1 | 4 | ode | 2.4e-10 | 2.5e-14 | 2.4e-10 | 2.4e-03 | 0 |
| S05_sequential/full_T1 | 1 | 4 | ode | 5.6e-11 | 4.2e-15 | 5.6e-11 | 5.6e-04 | 0 |
| S06_partial_measurement/ghz_idle | 1 | 8 | ode | 6.9e-10 | 5.2e-15 | 6.9e-10 | 6.9e-03 | 0 |
| S06_partial_measurement/ghz_A1Z | 1 | 8 | ode | 4.4e-10 | 2.7e-15 | 4.4e-10 | 4.4e-03 | 0 |
| S06_partial_measurement/ghz_A1X | 1 | 8 | ode | 1.0e-09 | 4.7e-15 | 1.0e-09 | 1.0e-02 | 0 |
| S06_partial_measurement/w_idle | 1 | 8 | ode | 7.7e-10 | 3.4e-15 | 7.7e-10 | 7.7e-03 | 0 |
| S06_partial_measurement/w_A1Z | 1 | 8 | ode | 3.4e-10 | 2.1e-15 | 3.4e-10 | 3.4e-03 | 0 |
| S06_partial_measurement/w_A1X | 1 | 8 | ode | 8.8e-10 | 2.3e-15 | 8.8e-10 | 8.8e-03 | 0 |
| S07_lossy_measurement/idle | 1 | 6 | ode | 1.3e-10 | 3.0e-14 | 1.3e-10 | 1.3e-03 | 0 |
| S07_lossy_measurement/bob_only | 1 | 6 | ode | 1.1e-10 | 2.2e-14 | 1.1e-10 | 1.1e-03 | 0 |
| S07_lossy_measurement/alice_lossy | 1 | 6 | ode | 5.2e-11 | 8.5e-15 | 5.2e-11 | 5.2e-04 | 0 |
| S07_lossy_measurement/alice_ideal | 1 | 6 | ode | 5.9e-11 | 8.6e-15 | 5.9e-11 | 5.9e-04 | 0 |
| S08_depolarization/B_markov | 1 | 4 | ode | 5.7e-10 | 1.7e-15 | 5.7e-10 | 5.7e-03 | 0 |
| S08_depolarization/AB_markov | 1 | 4 | ode | 2.9e-10 | 1.5e-15 | 2.9e-10 | 2.9e-03 | 0 |
| S08_depolarization/A_channel | 1 | 4 | ode | 5.1e-10 | 1.1e-15 | 5.1e-10 | 5.1e-03 | 0 |
| S08_depolarization/B_markov_fields | 1 | 4 | ode | 7.2e-10 | 6.6e-14 | 7.2e-10 | 7.2e-03 | 0 |
| S08_depolarization/AB_markov_fields | 1 | 4 | ode | 3.9e-10 | 4.5e-14 | 3.9e-10 | 3.9e-03 | 0 |
| S09_decoherence/dephasing | 1 | 4 | ode | 5.9e-10 | 3.6e-15 | 5.9e-10 | 5.9e-03 | 0 |
| S09_decoherence/thermal_B | 1 | 4 | ode | 2.9e-10 | 2.1e-15 | 2.9e-10 | 2.9e-03 | 0 |
| S09_decoherence/thermal_B_alice_monitor | 1 | 4 | ode | 1.7e-10 | 2.5e-14 | 1.7e-10 | 1.7e-03 | 0 |
| S09_decoherence/thermal_B_fields | 1 | 4 | ode | 6.0e-10 | 6.3e-14 | 6.0e-10 | 6.0e-03 | 0 |
| S09_decoherence/thermal_B_fields_alice_monitor | 1 | 4 | ode | 2.2e-10 | 3.0e-14 | 2.2e-10 | 2.2e-03 | 0 |
| S10_amplitude_damping/both | 1 | 4 | ode | 4.2e-10 | 1.8e-15 | 4.2e-10 | 4.2e-03 | 0 |
| S10_amplitude_damping/both_alice_extra | 1 | 4 | ode | 4.7e-10 | 3.6e-15 | 4.7e-10 | 4.7e-03 | 0 |
| S10_amplitude_damping/A_only | 1 | 4 | ode | 1.9e-09 | 1.7e-15 | 1.9e-09 | 1.9e-02 | 0 |
| S10_amplitude_damping/both_fields | 1 | 4 | ode | 6.2e-10 | 6.1e-14 | 6.2e-10 | 6.2e-03 | 0 |
| S11_phase_damping/events_noH | 1 | 4 | exact | 2.2e-16 | 2.2e-16 | 3.3e-16 | 8.8e-04 | 0 |
| S11_phase_damping/bob_events_noH | 1 | 4 | exact | 2.2e-16 | 2.2e-16 | 3.3e-16 | 8.1e-04 | 0 |
| S11_phase_damping/events | 1 | 4 | ode | 5.6e-10 | 2.3e-15 | 5.6e-10 | 5.6e-03 | 0 |
| S11_phase_damping/bob_events | 1 | 4 | ode | 8.2e-10 | 2.6e-15 | 8.2e-10 | 8.2e-03 | 0 |
| S11_phase_damping/continuous | 1 | 4 | ode | 5.6e-10 | 6.4e-14 | 5.6e-10 | 5.6e-03 | 0 |
| S12_local_environment/pm_idle | 1 | 24 | ode | 3.9e-10 | 4.6e-14 | 3.9e-10 | 3.9e-03 | 0 |
| S12_local_environment/pm_alice_pulse | 1 | 24 | ode | 4.4e-10 | 3.2e-13 | 4.4e-10 | 4.4e-03 | 0 |
| S12_local_environment/pm_alice_measure | 1 | 24 | ode | 3.7e-10 | 6.2e-14 | 3.7e-10 | 3.7e-03 | 0 |
| S12_local_environment/pm_alice_measure_X_and_kick | 1 | 24 | ode | 5.3e-10 | 8.2e-14 | 5.3e-10 | 5.3e-03 | 0 |
| S12_local_environment/pm_single_excitation | local_bob | 6 | ode | 6.3e-10 | 1.0e-13 | 6.3e-10 | 6.3e-03 | 0 |
| S12_local_environment/spin_bath_idle | 1 | 16 | ode | 2.6e-09 | 6.7e-15 | 2.6e-09 | 2.6e-02 | 0 |
| S12_local_environment/spin_bath_alice_measure | 1 | 16 | ode | 5.3e-10 | 3.9e-15 | 5.3e-10 | 5.3e-03 | 0 |
| S13_shared_mode/idle | 2 | 12 | ode | 6.8e-10 | 7.3e-14 | 6.8e-10 | 6.8e-03 | 0 |
| S13_shared_mode/alice_pi | 2 | 12 | ode | 1.7e-09 | 1.1e-13 | 1.7e-09 | 1.7e-02 | 0 |
| S13_shared_mode/alice_measure | 2 | 12 | ode | 2.3e-10 | 7.9e-14 | 2.3e-10 | 2.3e-03 | 0 |
| S13_shared_mode/chain_idle | 2 | 16 | ode | 1.3e-09 | 9.4e-14 | 1.3e-09 | 1.3e-02 | 0 |
| S13_shared_mode/chain_alice_pi | 2 | 16 | ode | 2.2e-09 | 1.8e-13 | 2.2e-09 | 2.2e-02 | 0 |
| S14_multi_time/alice_idle | 1 | 8 | ode | 3.8e-10 | 2.8e-14 | 3.8e-10 | 1.3e-02 | 0 |
| S14_multi_time/alice_unitaries | 1 | 8 | ode | 3.2e-10 | 3.2e-14 | 3.2e-10 | 1.3e-02 | 0 |
| S14_multi_time/alice_measurements | 1 | 8 | ode | 7.0e-11 | 2.2e-14 | 7.0e-11 | 1.2e-03 | 0 |
| S14_multi_time/alice_channels | 1 | 8 | ode | 2.2e-10 | 1.7e-14 | 2.2e-10 | 2.2e-03 | 0 |
| S14_multi_time/coupled_idle | 2 | 8 | ode | 4.0e-10 | 2.9e-14 | 4.0e-10 | 4.0e-03 | 0 |
| S14_multi_time/coupled_alice_unitaries | 2 | 8 | ode | 6.0e-10 | 3.4e-14 | 6.0e-10 | 6.0e-03 | 0 |

## По видам величин (максимум по всем сценариям)

| Величина | E0 vs R1 | E0 vs R2 | R1 vs R2 |
|---|---|---|---|
| bloch | 9.0e-07 | 9.0e-07 | 1.9e-09 |
| branch probabilities | 7.9e-11 | 9.4e-14 | 7.9e-11 |
| chsh | 4.9e-09 | 2.0e-13 | 4.9e-09 |
| concurrence | 4.0e-06 | 5.3e-08 | 4.0e-06 |
| conditional states | 9.3e-10 | 1.6e-13 | 9.3e-10 |
| corr | 1.2e-06 | 1.2e-06 | 2.6e-09 |
| joint | 5.2e-07 | 5.2e-07 | 9.7e-10 |
| mi | 3.5e-08 | 3.7e-13 | 3.5e-08 |
| reduced | 5.2e-07 | 5.2e-07 | 1.1e-09 |
| rho | 5.2e-07 | 5.2e-07 | 1.1e-09 |

## Аналитические эталоны (max |движок − формула|)

| Сценарий | Эталон | E0 | R1 | R2 | допуск |
|---|---|---|---|---|---|
| S01_preparation/ising_ideal | prep_concurrence | 1.7e-08 | 2.3e-08 | 1.9e-08 | 3.2e-04 |
| S08_depolarization/B_markov | depolarizing_bloch | 2.2e-16 | 2.0e-10 | 8.9e-16 | 1.0e-07 |
| S09_decoherence/dephasing | dephasing_coherence | 1.4e-16 | 5.2e-11 | 2.8e-15 | 1.0e-07 |
| S10_amplitude_damping/both | ad_concurrence_esd | 2.7e-09 | 2.7e-09 | 3.7e-09 | 3.2e-04 |
| S11_phase_damping/events_noH | phase_damping_events | 2.8e-17 | 2.2e-16 | 1.1e-16 | 1.0e-10 |
| S12_local_environment/pm_single_excitation | pseudomode_G | 2.5e-16 | 6.3e-10 | 7.7e-14 | 1.0e-07 |

## Многовременной процесс Боба

| Сравнение | max по вариантам S14 |
|---|---|
| E0 direct vs R1 direct | 3.6e-10 |
| E0 direct vs R2 direct | 6.0e-15 |
| R1 direct vs R2 direct | 3.6e-10 |
| E0 link product vs R1 direct | 3.6e-10 |
| E0 link product vs R2 direct | 5.9e-15 |
| E0 process tensor vs R2 tomography | 6.5e-16 |

## Сторона Боба: вариант против эталона, отличающегося только действиями Алисы

Наибольшее расстояние по времени. «Совместное» — изменение полного состояния (не сигнал).

| Вариант | кат. | ожидание | ρ_B: E0 | R1 | R2 | закон исходов Боба (max) | процесс Боба (max) | совместное (E0) |
|---|---|---|---|---|---|---|---|---|
| S02_alice_measurement/Z | 1 | equal | 2.2e-16 | 6.2e-12 | 2.2e-16 | 2.2e-16 | — | 3.5e-01 |
| S02_alice_measurement/X | 1 | equal | 1.7e-16 | 1.2e-11 | 2.3e-16 | 1.7e-16 | — | 4.5e-01 |
| S02_alice_measurement/Y | 1 | equal | 1.4e-16 | 1.6e-11 | 2.5e-16 | 2.2e-16 | — | 4.3e-01 |
| S02_alice_measurement/oblique | 1 | equal | 1.2e-16 | 2.2e-11 | 3.1e-16 | 2.2e-16 | — | 4.3e-01 |
| S03_alice_local_ops/unitary | 1 | equal | 3.5e-16 | 2.4e-12 | 2.0e-16 | 3.3e-16 | — | 4.5e-01 |
| S03_alice_local_ops/square_pulse_detuned | 1 | equal | 1.9e-16 | 1.2e-11 | 6.1e-16 | 2.8e-16 | — | 6.6e-01 |
| S03_alice_local_ops/cosine_pulse | 1 | equal | 8.0e-16 | 1.5e-11 | 5.4e-16 | 6.7e-16 | — | 5.8e-01 |
| S03_alice_local_ops/channel_ad | 1 | equal | 2.4e-16 | 1.0e-12 | 2.2e-16 | 2.2e-16 | — | 1.3e-01 |
| S03_alice_local_ops/sequence | 1 | equal | 3.3e-16 | 6.9e-12 | 3.5e-16 | 3.3e-16 | — | 7.6e-01 |
| S05_sequential/full | 1 | equal | 2.8e-16 | 2.6e-12 | 2.8e-16 | 3.6e-12 | — | 4.5e-01 |
| S05_sequential/full_T1 | 1 | equal | 3.1e-16 | 5.9e-12 | 6.1e-16 | 4.1e-12 | — | 4.1e-01 |
| S06_partial_measurement/ghz_A1Z | 1 | equal | 3.2e-16 | 2.0e-16 | 3.6e-16 | 1.7e-16 | — | 5.2e-01 |
| S06_partial_measurement/ghz_A1X | 1 | equal | 2.5e-16 | 1.5e-16 | 1.8e-16 | 2.2e-16 | — | 5.2e-01 |
| S06_partial_measurement/w_A1Z | 1 | equal | 3.6e-16 | 2.1e-12 | 5.3e-16 | 2.8e-16 | — | 5.0e-01 |
| S06_partial_measurement/w_A1X | 1 | equal | 2.0e-16 | 7.9e-12 | 3.1e-16 | 2.8e-16 | — | 5.1e-01 |
| S07_lossy_measurement/alice_lossy | 1 | equal | 2.8e-16 | 3.2e-11 | 5.3e-15 | 1.1e-11 | — | 3.8e-01 |
| S07_lossy_measurement/alice_ideal | 1 | equal | 9.8e-17 | 4.0e-11 | 6.2e-15 | 1.4e-11 | — | 4.7e-01 |
| S08_depolarization/AB_markov | 1 | equal | 3.9e-16 | 1.0e-10 | 7.2e-16 | 6.7e-16 | — | 1.7e-01 |
| S08_depolarization/A_channel | 1 | equal | 2.2e-16 | 5.4e-11 | 6.4e-16 | 6.7e-16 | — | 2.5e-01 |
| S08_depolarization/AB_markov_fields | 1 | equal | 3.9e-16 | 8.3e-13 | 2.6e-15 | 2.7e-15 | — | 1.7e-01 |
| S09_decoherence/thermal_B_alice_monitor | 1 | equal | 5.6e-17 | 4.5e-11 | 7.4e-16 | 7.2e-16 | — | 2.3e-01 |
| S09_decoherence/thermal_B_fields_alice_monitor | 1 | equal | 1.6e-16 | 1.3e-11 | 1.8e-15 | 1.7e-15 | — | 3.1e-01 |
| S10_amplitude_damping/both_alice_extra | 1 | equal | 5.1e-16 | 2.2e-11 | 2.0e-15 | 2.0e-15 | — | 2.7e-01 |
| S11_phase_damping/events | 1 | equal | 3.3e-16 | 1.2e-12 | 2.5e-16 | 3.9e-16 | — | 1.6e-01 |
| S12_local_environment/pm_alice_pulse | 1 | equal | 1.6e-15 | 5.5e-11 | 2.0e-14 | 1.9e-14 | — | 9.8e-01 |
| S12_local_environment/pm_alice_measure | 1 | equal | 2.1e-15 | 7.2e-11 | 1.8e-14 | 1.8e-14 | — | 3.0e-01 |
| S12_local_environment/pm_alice_measure_X_and_kick | 1 | equal | 1.2e-15 | 1.5e-11 | 1.8e-14 | 1.7e-14 | — | 5.4e-01 |
| S12_local_environment/spin_bath_alice_measure | 1 | equal | 3.1e-16 | 1.0e-10 | 3.9e-16 | 4.4e-16 | — | 5.0e-01 |
| S13_shared_mode/alice_pi | 2 | differ | 5.2e-01 | 5.2e-01 | 5.2e-01 | 2.8e-14 | — | 1.0e+00 |
| S13_shared_mode/alice_measure | 2 | differ | 2.0e-02 | 2.0e-02 | 2.0e-02 | 2.1e-14 | — | 3.4e-01 |
| S13_shared_mode/chain_alice_pi | 2 | differ | 5.7e-01 | 5.7e-01 | 5.7e-01 | 3.9e-14 | — | 1.0e+00 |
| S14_multi_time/alice_unitaries | 1 | equal | 4.5e-16 | 2.8e-12 | 1.6e-15 | 1.4e-15 | 1.9e-10 | 9.9e-01 |
| S14_multi_time/alice_measurements | 1 | equal | 3.4e-16 | 3.0e-11 | 1.7e-14 | 6.1e-15 | 4.4e-10 | 5.3e-01 |
| S14_multi_time/alice_channels | 1 | equal | 6.2e-16 | 3.0e-11 | 1.3e-14 | 6.2e-15 | 6.9e-11 | 2.5e-01 |
| S14_multi_time/coupled_alice_unitaries | 2 | differ | 3.3e-01 | 3.3e-01 | 3.3e-01 | 2.1e-15 | 4.3e-01 | 9.9e-01 |

## Квантовые траектории против E0

| Сценарий | seed | N | элементов | вне допуска | худшее отношение | max ст. ошибка |
|---|---|---|---|---|---|---|
| S05_sequential/full_T1 | 5202 | 20000 | 624 | 0 | 0.22 | 3.5e-03 |
| S07_lossy_measurement/alice_lossy | 5203 | 20000 | 1078 | 0 | 0.50 | 3.5e-03 |
| S08_depolarization/AB_markov_fields | 5204 | 20000 | 1008 | 0 | 0.47 | 2.0e-03 |
| S09_decoherence/thermal_B_fields_alice_monitor | 5205 | 20000 | 1008 | 0 | 0.31 | 2.1e-03 |
| S10_amplitude_damping/both_fields | 5206 | 20000 | 1488 | 0 | 0.56 | 2.4e-03 |
| S12_local_environment/pm_alice_measure | 5207 | 20000 | 3720 | 0 | 0.34 | 2.3e-03 |
| S13_shared_mode/alice_measure | 5208 | 20000 | 2046 | 0 | 0.38 | 2.4e-03 |

## Чувствительность сравнения: намеренные ошибки

| Ошибка | Сценарий | Отмечено величин | Худшее отношение к допуску |
|---|---|---|---|
| lowering operator of B replaced by its adjoint | S10_amplitude_damping/both_fields | 390 | 1.4e+07 |
| one GKSL rate wrong by 0.1 % | S08_depolarization/B_markov | 180 | 1.8e+03 |
| sign of Bob's Z field | S02_alice_measurement/Z | 106 | 9.5e+06 |
| two measurements swapped in time | S05_sequential/full | 404 | 8.6e+06 |
| tensor factors of the initial state swapped | S09_decoherence/dephasing | 292 | 3.4e+06 |
| measurement operators complex-conjugated | S02_alice_measurement/Y | 24 | 2.8e+06 |
| Bob's mode truncated at one excitation instead of two | S12_local_environment/pm_idle | 311 | 1.1e+06 |
