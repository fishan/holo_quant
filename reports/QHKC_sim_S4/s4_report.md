# QHKC-sim S4 — альтернативные модели (исследовательский прогон)

Конфигурация `configs/qhkc_sim_s4.json` (sha256 `6d3769079dd21497…`), коммит `4a22c7e`, время 203 с. Отчёт сгенерирован автоматически; разбор — в README.md.

## Предсказания (записаны до прогона)

| ID | Эксп. | Итог | Ключевые значения |
|---|---|---|---|
| Q1 | M1 | подтверждено | standard_chsh = 2.83; standard_local = нет; standard_ns = 0; collapse_chsh = 2.27; collapse_chsh_analytic = 2.27; collapse_ns = 0; nonlinear_reduced_ns = 0 |
| Q2 | M1 | подтверждено | chsh_family_ns = 0; probe_a_to_b = 0.146; analytic = 0.146; probe_b_to_a = 0; chsh_family_chsh = 2.83 |
| Q3 | M1 | подтверждено | tb_eq_ns = 0.00129; tb_eq_6se = 0.006; tb_eq_chsh = -2.83; tb_noneq_a_to_b = 0.0682; pr_chsh = 4; pr_ns = 0; pr_local = нет; white_local = да; signalling_control = 1 |
| Q4 | M2 | подтверждено | linear_models_max_d_bob = 8.33e-16; branchwise_others_max_d_bob = 6.99e-15 |
| Q5 | M3 | подтверждено | max_error = 5.11e-14; max_at_zero_cases = 4.44e-16 |
| Q6 | M4 | подтверждено | unravel_distance = 0.00823; bound = 0.134; premeasure_max_d_bob = 2.22e-16; premeasure_min_d_ab = 0.5 |
| Q7 | M5 | подтверждено | max_correlator_z = 2.66; six_se = 0.00849 |
| Q8 | M6 | подтверждено |  |

## M1 — ящики Белла (Алиса в t = 0, Боб в t = 1)

### семейство настроек `chsh`

| модель | CHSH | сигнал A→B | сигнал B→A | локален | SE МК |
|---|---|---|---|---|---|
| standard | 2.8284 | 0.00e+00 | 0.00e+00 | нет | 0.0e+00 |
| collapse | 2.2720 | 0.00e+00 | 0.00e+00 | нет | 0.0e+00 |
| nonlinear_branchwise | 2.8284 | 0.00e+00 | 0.00e+00 | нет | 0.0e+00 |
| nonlinear_reduced | 2.8284 | 0.00e+00 | 0.00e+00 | нет | 0.0e+00 |
| toner_bacon_delta=0 | -2.8281 | 1.29e-03 | 7.73e-04 | нет | 5.0e-04 |
| toner_bacon_delta=0.6 | -2.8289 | 6.82e-02 | 4.87e-04 | нет | 5.0e-04 |
| pr_box | 4.0000 | 0.00e+00 | 0.00e+00 | нет | 0.0e+00 |
| white_noise | 0.0000 | 0.00e+00 | 0.00e+00 | да | 0.0e+00 |
| signalling_control | 0.0000 | 1.00e+00 | 0.00e+00 | нет | 0.0e+00 |

### семейство настроек `probe`

| модель | CHSH | сигнал A→B | сигнал B→A | локален | SE МК |
|---|---|---|---|---|---|
| standard | -0.7071 | 0.00e+00 | 0.00e+00 | да | 0.0e+00 |
| collapse | -0.4289 | 0.00e+00 | 0.00e+00 | да | 0.0e+00 |
| nonlinear_branchwise | -0.6444 | 1.46e-01 | 0.00e+00 | нет | 0.0e+00 |
| nonlinear_reduced | -0.7071 | 0.00e+00 | 0.00e+00 | да | 0.0e+00 |
| toner_bacon_delta=0 | 0.7091 | 7.47e-04 | 1.03e-03 | нет | 5.0e-04 |
| toner_bacon_delta=0.6 | 0.7044 | 4.84e-02 | 7.81e-04 | нет | 5.0e-04 |
| pr_box | 4.0000 | 0.00e+00 | 0.00e+00 | нет | 0.0e+00 |
| white_noise | 0.0000 | 0.00e+00 | 0.00e+00 | да | 0.0e+00 |
| signalling_control | 0.0000 | 1.00e+00 | 0.00e+00 | нет | 0.0e+00 |

## M2 — анализатор Alice → Bob для моделей с состояниями

| действие | standard | collapse | nonlinear_branchwise | nonlinear_reduced |
|---|---|---|---|---|
| idle | no_change (0.0e+00) | no_change (0.0e+00) | no_change (0.0e+00) | no_change (0.0e+00) |
| gate_x | joint_only (0.0e+00) | joint_only (0.0e+00) | joint_only (0.0e+00) | joint_only (0.0e+00) |
| pulse_pi2_y_cosine | joint_only (2.7e-16) | joint_only (5.6e-16) | joint_only (2.2e-16) | joint_only (2.2e-16) |
| channel_depolarizing_0.5 | joint_only (5.6e-17) | joint_only (5.6e-17) | joint_only (5.6e-17) | joint_only (5.6e-17) |
| measure_z | joint_only (0.0e+00) | joint_only (0.0e+00) | joint_only (1.1e-16) | joint_only (0.0e+00) |
| measure_x | joint_only (0.0e+00) | joint_only (0.0e+00) | joint_only (0.0e+00) | joint_only (0.0e+00) |
| measure_xz45 | joint_only (0.0e+00) | joint_only (0.0e+00) | observer_changed_WITHOUT_flagged_channel (3.1e-01) | joint_only (0.0e+00) |
| weak_z_0.3 | joint_only (0.0e+00) | joint_only (0.0e+00) | joint_only (7.0e-15) | joint_only (0.0e+00) |
| trine | joint_only (5.6e-17) | joint_only (5.6e-17) | joint_only (9.7e-16) | joint_only (5.6e-17) |
| sic | joint_only (1.1e-16) | joint_only (1.1e-16) | joint_only (5.3e-16) | joint_only (1.2e-16) |
| sequential_zx | joint_only (0.0e+00) | joint_only (0.0e+00) | joint_only (1.1e-16) | joint_only (0.0e+00) |
| monitor_weak_z | joint_only (7.5e-16) | joint_only (7.5e-16) | joint_only (1.4e-15) | joint_only (7.5e-16) |
| continuous_dephasing | joint_only (0.0e+00) | joint_only (0.0e+00) | joint_only (0.0e+00) | joint_only (0.0e+00) |
| local_mode_coupling | joint_only (0.0e+00) | joint_only (5.6e-17) | joint_only (8.3e-16) | joint_only (8.3e-16) |

## M3 — нелинейная модель: доза–эффект

Макс. отклонение ⟨σ_y⟩_B от sin θ · sin(2ε cos θ t): 5.1e-14 на 35 комбинациях (ε, θ) × 5 моментов.

Экспериментальная граница (Bollinger et al., PRL 63, 1031 (1989): nonlinear term < 4e-27 of the 303 MHz 9Be+ transition energy): ε ≈ 7.62e-18 с⁻¹.

| время | сдвиг ⟨σ_y⟩ Боба | пар для 5σ |
|---|---|---|
| t=1s | 7.62e-18 | 4.3e+35 |
| t=1000s | 7.62e-15 | 4.3e+29 |
| t=3.15e+07s | 2.40e-10 | 4.3e+20 |

## M4 — модель коллапса

Раскрутка скачками: D(среднее траекторий, ГКСЛ) = 0.00823 (граница 0.134); когерентность 0.1820 против 0.1839 (аналитика 0.1839).

| модель | действие | категория | d_ab | d_bob | I(A:B) в конце |
|---|---|---|---|---|---|
| collapse_pointer | idle | no_change | 0 | 0.0e+00 | 2.000 |
| collapse_pointer | premeasure_z | joint_only | 0.5 | 0.0e+00 | 1.000 |
| collapse_pointer | premeasure_x | joint_only | 0.5 | 2.2e-16 | 1.000 |
| standard | idle | no_change | 0 | 0.0e+00 | 2.000 |
| standard | premeasure_z | joint_only | 0.5 | 0.0e+00 | 1.000 |
| standard | premeasure_x | joint_only | 0.5 | 2.2e-16 | 1.000 |

| объект | Γ_GRW, с⁻¹ | время коллапса, с |
|---|---|---|
| one nucleon, 0.1 nm | 2.50e-23 | 4.00e+22 |
| 1e10 nucleons (~ 1e-17 kg), 1 um | 1.00e-06 | 1.00e+06 |
| 1e15 nucleons (~ 1e-12 kg), 1 um | 1.00e-01 | 1.00e+01 |
| 1e20 nucleons (~ 0.17 mg), 1 um | 1.00e+04 | 1.00e-04 |

## M5 — Toner–Bacon вне равновесия

| δ | макс. зависимость ⟨B⟩ от оси Алисы | 6 SE | макс. |z| коррелятора |
|---|---|---|---|
| 0 | 0.0029 | 0.0085 | 2.61 |
| 0.2 | 0.0427 | 0.0085 | 1.82 |
| 0.6 | 0.1357 | 0.0085 | 2.66 |
| 1 | 0.2285 | 0.0085 | 1.35 |

## M6 — шумные PR-ящики

| v | CHSH | сигнал | локален |
|---|---|---|---|
| 0 | 0.000 | 0.0e+00 | да |
| 0.25 | 1.000 | 0.0e+00 | да |
| 0.45 | 1.800 | 0.0e+00 | да |
| 0.5 | 2.000 | 0.0e+00 | да |
| 0.55 | 2.200 | 0.0e+00 | нет |
| 0.75 | 3.000 | 0.0e+00 | нет |
| 1 | 4.000 | 0.0e+00 | нет |

