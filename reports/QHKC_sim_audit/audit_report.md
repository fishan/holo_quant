# QHKC-sim — аудит S3, S4, S6 (исследовательский прогон)

Конфигурация `configs/qhkc_sim_audit.json` (sha256 `f0a22af5572c313b…`), коммит `87e5f9c`, время 558 с. Отчёт сгенерирован автоматически; разбор — docs/qhkc_sim/AUDIT.md.

## Предсказания (записаны до прогона)

| ID | Что | Итог | Ключевые значения |
|---|---|---|---|
| AU1 | inventory | подтверждено | scenarios = 44; scenarios_ok = да; models_ok = да; category_2_scenarios = 13; unlabelled_terms = 0; collapse_multi_subsystem_terms = 0 |
| AU2 | physicality | подтверждено | max_completeness_error = 4.44e-16; min_choi_eig = -2.3e-16; min_gksl_rate = 0.0521; trajectories = 162; prob_sum_error = 2.84e-14; trace_error = 4.44e-16; hermiticity_error = 5.07e-15; min_eig = -1.21e-14 |
| AU3 | Toner-Bacon taint | подтверждено | cut_identical_and_zero = да; bit_outputs_differ = да; six_se = 0.00849 |
| AU4 | sampler taint | подтверждено | bob_first_local_identical = да; bob_first_positive_differ = да; joint_v1_differs_with_records = да; joint_v1_identical_without_records = да; gof_min_holm_p = 0.0647 |
| AU5 | seed oracle on the S6 v1 packages | подтверждено | truth_regenerated_all = да; basis_replay_exact = да; packages = 20 |
| AU6 | S6 rerun (export v2, bob_first) | подтверждено | bob_reads_clean = да; opaque_names = да; fingerprints_identical = да; local_min_holm_p = 1; max_abs_auc_difference = 0.00875 |
| AU7 | S3 E6 rerun (bob_first) | **не подтверждено** | local_chance_equivalent = нет; local_min_holm_p = 0.182; gof_min_holm_p = 0.759 |
| AU8 | S4 reclassified | подтверждено | branchwise_measurement_t1 = 0.146; analytic = 0.146; branchwise_channel_max = 0; rho_ab_measurement_vs_channel = 0; category1_exact_max = 8.33e-16; category1_mc_within_noise = да; pr_chsh = 4; signalling_box_chsh = 0 |

## AU1 — инвентаризация каналов

| сценарий | категория | ожидалось | помеченные / найденные связи |
|---|---|---|---|
| E1/phi_plus/ideal | 1 | 1 | — |
| E1/partial/ideal | 1 | 1 | — |
| E1/werner/ideal | 1 | 1 | — |
| E1/phi_plus/noisy | 1 | 1 | — |
| E1/partial/noisy | 1 | 1 | — |
| E1/werner/noisy | 1 | 1 | — |
| E2/ideal_no_modes | 1 | 1 | — |
| E2/noisy_no_modes | 1 | 1 | — |
| E3/partial_noisy_MA_MB | 1 | 1 | — |
| E4a/pseudomode | 1 | 1 | — |
| E4a/markov | 1 | 1 | — |
| E4b/separate | 1 | 1 | — |
| E4b/exchange_xy | 2 | 2 | exchange_xy(0.5) A-B |
| E4b/shared_mode | 2 | 2 | shared_mode(1, 0.5) |
| E4d/backflow | 1 | 1 | — |
| E5a/marginals_of_partial | 1 | 1 | — |
| E5a/marginals_of_werner | 1 | 1 | — |
| E5a/generic_pure_product | 1 | 1 | — |
| E5b/mirror | 1 | 1 | — |
| E5c/zz/phi_plus | 2 | 2 | exchange_zz(0.5) A-B |
| E5c/zz/generic_product | 2 | 2 | exchange_zz(0.5) A-B |
| E5c/xy/phi_plus | 2 | 2 | exchange_xy(0.5) A-B |
| E5c/xy/generic_product | 2 | 2 | exchange_xy(0.5) A-B |
| E5c/heisenberg/phi_plus | 2 | 2 | exchange_heisenberg(0.5) A-B |
| E5c/heisenberg/generic_product | 2 | 2 | exchange_heisenberg(0.5) A-B |
| E5c/shared_mode/phi_plus | 2 | 2 | shared_mode(1, 0.5) |
| E5c/shared_mode/generic_product | 2 | 2 | shared_mode(1, 0.5) |
| E5d/numerics | 1 | 1 | — |
| E6/phi_plus/measure_z_vs_x | 1 | 1 | — |
| E6/phi_plus/pulse_vs_idle | 1 | 1 | — |
| E6/phi_plus/reset_vs_idle | 1 | 1 | — |
| E6/phi_plus/local_mode_vs_idle | 1 | 1 | — |
| E6/phi_plus/monitor_vs_idle | 1 | 1 | — |
| E6/phi_plus/POSITIVE_coupling_xy_pulse_vs_idle | 2 | 2 | exchange_xy(0.5) A-B |
| E6/partial/measure_z_vs_x | 1 | 1 | — |
| E6/partial/pulse_vs_idle | 1 | 1 | — |
| E6/partial/reset_vs_idle | 1 | 1 | — |
| E6/partial/local_mode_vs_idle | 1 | 1 | — |
| E6/partial/monitor_vs_idle | 1 | 1 | — |
| E6/partial/POSITIVE_coupling_xy_pulse_vs_idle | 2 | 2 | exchange_xy(0.5) A-B |
| S6/phi_plus__measure_z_vs_measure_x | 1 | 1 | — |
| S6/partial__pulse_pi2_y_cosine_vs_idle | 1 | 1 | — |
| S6/partial__local_mode_coupling_vs_idle | 1 | 1 | — |
| S6/partial__pulse_pi_x_square_vs_idle__coupling_xy | 2 | 2 | exchange_xy(0.5) A-B |

| модель | категория | ожидалось | каналы |
|---|---|---|---|
| standard | 1 | 1 | — |
| collapse | 1 | 1 | — |
| nonlinear_branchwise | 3 | 3 | remote_state_reduction A->B (any party -> the nonlinear system) |
| nonlinear_reduced | 1 | 1 | — |
| toner_bacon(bit) | 3 | 3 | classical_bit A->B |
| toner_bacon(bit cut) | 1 | 1 | — |
| pr_box | 1 | 1 | — |
| white_noise | 1 | 1 | — |
| signalling_box | 3 | 3 | box_definition A->B |
| quantum_box | 1 | 1 | — |

## AU3 — Тонер–Бэкон: бит включён / перерезан

| δ | сигнал (бит) | выходы Боба не зависят от оси Алисы (бит) | сигнал (бит перерезан) | не зависят (перерезан) | CHSH (перерезан) |
|---|---|---|---|---|---|
| 0 | 0.0019 | нет | 0.0000 | да | -1.4092 |
| 0.2 | 0.0456 | нет | 0.0000 | да | -1.4132 |
| 0.6 | 0.1369 | нет | 0.0000 | да | -1.4119 |
| 1 | 0.2263 | нет | 0.0000 | да | -1.4143 |

## AU4 — генератор записей Боба: символ 0 против символа 1 при одинаковой случайности

| условие | у Алисы есть запись | положит. контроль | точный TV Боба | различающихся слотов bob_first | joint_v1 |
|---|---|---|---|---|---|
| E6/phi_plus/measure_z_vs_x | да | нет | 0.0e+00 | 0 / 10240 | 1169 / 10240 |
| E6/phi_plus/pulse_vs_idle | нет | нет | 2.2e-16 | 0 / 10240 | 0 / 10240 |
| E6/phi_plus/reset_vs_idle | нет | нет | 0.0e+00 | 0 / 10240 | 0 / 10240 |
| E6/phi_plus/local_mode_vs_idle | нет | нет | 0.0e+00 | 0 / 10240 | 0 / 10240 |
| E6/phi_plus/monitor_vs_idle | да | нет | 4.4e-16 | 0 / 10240 | 2168 / 10240 |
| E6/phi_plus/POSITIVE_coupling_xy_pulse_vs_idle | нет | да | 8.7e-02 | 187 / 10240 | 178 / 10240 |
| E6/partial/measure_z_vs_x | да | нет | 0.0e+00 | 0 / 10240 | 1511 / 10240 |
| E6/partial/pulse_vs_idle | нет | нет | 1.1e-16 | 0 / 10240 | 0 / 10240 |
| E6/partial/reset_vs_idle | нет | нет | 0.0e+00 | 0 / 10240 | 0 / 10240 |
| E6/partial/local_mode_vs_idle | нет | нет | 0.0e+00 | 0 / 10240 | 0 / 10240 |
| E6/partial/monitor_vs_idle | да | нет | 6.7e-16 | 0 / 10240 | 1852 / 10240 |
| E6/partial/POSITIVE_coupling_xy_pulse_vs_idle | нет | да | 1.4e-01 | 403 / 10240 | 424 / 10240 |
| S6/phi_plus__measure_z_vs_measure_x | да | нет | 0.0e+00 | 0 / 10240 | 1128 / 10240 |
| S6/partial__pulse_pi2_y_cosine_vs_idle | нет | нет | 1.1e-16 | 0 / 10240 | 0 / 10240 |
| S6/partial__local_mode_coupling_vs_idle | нет | нет | 0.0e+00 | 0 / 10240 | 0 / 10240 |
| S6/partial__pulse_pi_x_square_vs_idle__coupling_xy | нет | да | 1.4e-01 | 420 / 10240 | 399 / 10240 |

## AU5 — атака через seed на старые пакеты S6 (формат v1, только чтение)

| условие | у Алисы есть запись | порядок символов восстановлен из seed | AUC атаки на ключ |
|---|---|---|---|
| partial__local_mode_coupling_vs_idle | нет | 5/5 | 0.5000 |
| partial__pulse_pi2_y_cosine_vs_idle | нет | 5/5 | 0.5000 |
| partial__pulse_pi_x_square_vs_idle__coupling_xy | нет | 5/5 | 1.0000 |
| phi_plus__measure_z_vs_measure_x | да | 5/5 | 1.0000 |

## AU6 — повтор S6: экспорт v2, генератор bob_first

| условие | AUC Vectron | AUC MF | AUC атаки через seed |
|---|---|---|---|
| partial__local_mode_coupling_vs_idle | 0.5177 | 0.5157 | 0.5000 |
| phi_plus__measure_z_vs_measure_x | 0.5052 | 0.5032 | 0.5000 |
| partial__pulse_pi_x_square_vs_idle__coupling_xy | 0.1081 | 0.0994 | 1.0000 |
| partial__pulse_pi2_y_cosine_vs_idle | 0.4902 | 0.4889 | 0.5000 |

## AU7 — повтор S3 E6 с генератором bob_first

| условие | точный TV Боба | AUC mf_delta | AUC kh_delta | AUC marginal | AUC mf_energy |
|---|---|---|---|---|---|
| phi_plus/measure_z_vs_x | 0.0e+00 | 0.5078 | 0.5079 | 0.5185 | 0.5143 |
| phi_plus/pulse_vs_idle | 2.2e-16 | 0.4989 | 0.4984 | 0.4755 | 0.4889 |
| phi_plus/reset_vs_idle | 0.0e+00 | 0.4815 | 0.4818 | 0.5131 | 0.5056 |
| phi_plus/local_mode_vs_idle | 0.0e+00 | 0.5240 | 0.5255 | 0.5095 | 0.5104 |
| phi_plus/monitor_vs_idle | 4.4e-16 | 0.5063 | 0.5067 | 0.5078 | 0.4944 |
| phi_plus/POSITIVE_coupling_xy_pulse_vs_idle | 8.7e-02 | 0.2952 | 0.2976 | 0.4996 | 0.5845 |
| partial/measure_z_vs_x | 0.0e+00 | 0.4958 | 0.4958 | 0.5030 | 0.4776 |
| partial/pulse_vs_idle | 1.1e-16 | 0.5012 | 0.5023 | 0.5025 | 0.5058 |
| partial/reset_vs_idle | 0.0e+00 | 0.5354 | 0.5349 | 0.5169 | 0.5146 |
| partial/local_mode_vs_idle | 0.0e+00 | 0.4798 | 0.4809 | 0.5132 | 0.4931 |
| partial/monitor_vs_idle | 6.7e-16 | 0.4935 | 0.4962 | 0.4864 | 0.5037 |
| partial/POSITIVE_coupling_xy_pulse_vs_idle | 1.4e-01 | 0.0954 | 0.0954 | 0.4810 | 0.7963 |

## AU8 — S4 после переклассификации

### Зависимость нелинейной модели от разложения на ветви

ρ_AB после измерения (среднее) и после канала с теми же проекторами: D = 0.0e+00.

| модель | действие | d(ρ_B) по времени [0.0, 0.5, 1.0, 2.0] |
|---|---|---|
| standard | measurement_2_branches | 0.00e+00, 0.00e+00, 0.00e+00, 0.00e+00 |
| standard | channel_1_branch | 0.00e+00, 0.00e+00, 0.00e+00, 0.00e+00 |
| nonlinear_reduced | measurement_2_branches | 0.00e+00, 0.00e+00, 0.00e+00, 0.00e+00 |
| nonlinear_reduced | channel_1_branch | 0.00e+00, 0.00e+00, 0.00e+00, 0.00e+00 |
| nonlinear_branchwise | measurement_2_branches | 0.00e+00, 7.44e-02, 1.46e-01, 2.65e-01 |
| nonlinear_branchwise | channel_1_branch | 0.00e+00, 0.00e+00, 0.00e+00, 0.00e+00 |

### Ящики Белла: категория, нарушение Белла и сигнал — раздельно

семейство `chsh`

| модель | категория | CHSH | нарушение Белла | сигнал A→B | сверх шума |
|---|---|---|---|---|---|
| standard | 1 | 2.8284 | да | 0.00e+00 | нет |
| collapse | 1 | 2.2720 | да | 0.00e+00 | нет |
| nonlinear_branchwise | 3 | 2.8284 | да | 0.00e+00 | нет |
| nonlinear_reduced | 1 | 2.8284 | да | 0.00e+00 | нет |
| toner_bacon_delta=0 | 3 | -2.8281 | да | 1.29e-03 | нет |
| toner_bacon_delta=0.6 | 3 | -2.8289 | да | 6.82e-02 | да |
| pr_box | 1 | 4.0000 | да | 0.00e+00 | нет |
| white_noise | 1 | 0.0000 | нет | 0.00e+00 | нет |
| signalling_control | 3 | 0.0000 | нет | 1.00e+00 | да |
| toner_bacon_delta=0_bit_cut | 1 | -1.4174 | нет | 6.30e-04 | нет |
| toner_bacon_delta=0.6_bit_cut | 1 | -1.4138 | нет | 7.31e-04 | нет |

семейство `probe`

| модель | категория | CHSH | нарушение Белла | сигнал A→B | сверх шума |
|---|---|---|---|---|---|
| standard | 1 | -0.7071 | нет | 0.00e+00 | нет |
| collapse | 1 | -0.4289 | нет | 0.00e+00 | нет |
| nonlinear_branchwise | 3 | -0.6444 | нет | 1.46e-01 | да |
| nonlinear_reduced | 1 | -0.7071 | нет | 0.00e+00 | нет |
| toner_bacon_delta=0 | 3 | 0.7091 | нет | 7.47e-04 | нет |
| toner_bacon_delta=0.6 | 3 | 0.7044 | нет | 4.84e-02 | да |
| pr_box | 1 | 4.0000 | да | 0.00e+00 | нет |
| white_noise | 1 | 0.0000 | нет | 0.00e+00 | нет |
| signalling_control | 3 | 0.0000 | нет | 1.00e+00 | да |
| toner_bacon_delta=0_bit_cut | 1 | 0.3520 | нет | 9.00e-05 | нет |
| toner_bacon_delta=0.6_bit_cut | 1 | 0.3531 | нет | 9.76e-04 | нет |

### Анализатор Alice → Bob по моделям

| модель | категория | max d(ρ_B) | категории действий |
|---|---|---|---|
| standard | 1 | 7.49e-16 | joint_only, no_change |
| collapse | 1 | 7.49e-16 | joint_only, no_change |
| nonlinear_branchwise | 3 | 3.09e-01 | joint_only, no_change, observer_changed_via_model_channel |
| nonlinear_reduced | 1 | 8.33e-16 | joint_only, no_change |
