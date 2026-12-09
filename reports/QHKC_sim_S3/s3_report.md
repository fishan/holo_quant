# QHKC-sim S3 — эксперименты Alice → Bob (стандартная КМ, исследовательский прогон)

Конфигурация `configs/qhkc_sim_s3.json` (sha256 `7c77b387e7f67c05…`), коммит `6e249ae`, время 784 с. Отчёт сгенерирован автоматически; разбор — в README.md.

## Предсказания (записаны до прогона)

| ID | Эксп. | Итог | Ключевые значения |
|---|---|---|---|
| P1 | E1 | подтверждено | max_d_bob = 3.37e-15; max_tv = 3.39e-15; max_holevo = 3.33e-16 |
| P2 | E1 | подтверждено | min_over_actions_of_max_d_full = 0.0132 |
| P3 | E1 | **не подтверждено** | unitary_max_abs_change_chsh_conc_mi = 1.7e-08; unitary_min_d_T = 1.73; max_increase_conc_or_mi = 5.6e-10 |
| P4 | E1 | подтверждено | min_record_info = 0.0479; min_steering = 0.128; max_d_bob = 1.55e-15; max_consistency = 1.08e-15 |
| P5 | E2 | подтверждено | pulse_analytic_error = 5.24e-16; equal_area_pairwise_no_detuning = 1.26e-07; equal_area_pairwise_detuned = 0.982; dephasing_analytic_error = 8.88e-16; timing_range_z = 1.39e-16; timing_range_x = 0.128; max_d_bob = 2.83e-15 |
| P6 | E3 | подтверждено | max_tv_all_measurements = 1.19e-15; n_measurements = 70; correlator_max_error = 4.44e-16; bob_own_sequential_d = 0.38; b_to_a_max = 1.24e-15 |
| P7 | E4 | **не подтверждено** | alice_memory_pseudomode = 0.188; alice_causal_break = 0.00943; alice_memory_markov = 3.55e-15; bob_pt_max_distance_separate = 3.56e-16; bob_memory_min = 0.015; bob_memory_spread = 2.22e-15; bob_pt_max_distance_flagged = 0.248; bob_pt_min_over_flagged_variants = 0.203; min_blp_joint = 0; max_d_bob_backflow = 6.66e-16 |
| P8 | E5 | подтверждено | product_max = 2.83e-15; mirror_min_d_bob = 0.0188; all_flagged = да |
| P9 | E6 | **не подтверждено** | local_all_chance_equivalent = да; local_min_holm_p = 1; positive_min_mf_auc = 0.0971; max_abs_mf_minus_kh = 0.00141; mc_gof_min_holm_p = 0.95; local_auc_range = [0.4748, 0.518985] |

## E1 — каталог действий Алисы

Максимумы по времени. d_full — всё состояние, d_ab — пара, d_bob — Боб, TV — его статистика (максимум по каталогу), readout — совместная статистика (Паули × Паули), rec_info — взаимная информация «запись Алисы : исход Боба».

### phi_plus/ideal

| действие | категория | d_full | d_ab | d_bob | TV Боба | readout | ΔCHSH | ΔI | rec_info | steering |
|---|---|---|---|---|---|---|---|---|---|---|
| idle | no_change | 0 | 0 | 0.0e+00 | 0.0e+00 | 0 | 0 | 0 | 0 | 0 |
| gate_x | joint_only | 1 | 1 | 0.0e+00 | 0.0e+00 | 1 | 0 | 0 | 0 | 0 |
| gate_h | joint_only | 1 | 1 | 5.6e-17 | 1.1e-16 | 1 | 4.44e-16 | 4.44e-16 | 0 | 0 |
| pulse_pi_x_square | joint_only | 1 | 1 | 1.0e-16 | 8.3e-17 | 1 | 4.44e-16 | 4.44e-16 | 0 | 0 |
| pulse_pi2_y_cosine | joint_only | 0.707 | 0.707 | 2.2e-16 | 2.8e-16 | 0.5 | 8.88e-16 | 4.44e-16 | 0 | 0 |
| pulse_pi_gauss_detuned | joint_only | 0.998 | 0.998 | 6.6e-16 | 6.4e-16 | 0.955 | 1.33e-15 | 4.44e-16 | 0 | 0 |
| channel_depolarizing_0.5 | joint_only | 0.375 | 0.375 | 5.6e-17 | 8.3e-17 | 0.25 | 1.41 | 1.55 | 0 | 0 |
| channel_amplitude_damping_0.7 | joint_only | 0.461 | 0.461 | 2.8e-17 | 5.6e-17 | 0.35 | 1.28 | 1.32 | 0 | 0 |
| channel_dephasing_0.5 | joint_only | 0.25 | 0.25 | 1.1e-16 | 2.2e-16 | 0.25 | 0.592 | 0.811 | 0 | 0 |
| channel_reset_0 | joint_only | 0.809 | 0.809 | 0.0e+00 | 0.0e+00 | 0.5 | 2.83 | 2 | 0 | 0 |
| measure_z | joint_only | 0.5 | 0.5 | 0.0e+00 | 0.0e+00 | 0.5 | 0.828 | 1 | 1 | 0.5 |
| measure_x | joint_only | 0.5 | 0.5 | 0.0e+00 | 0.0e+00 | 0.5 | 0.828 | 1 | 1 | 0.5 |
| measure_xz45 | joint_only | 0.5 | 0.5 | 0.0e+00 | 2.8e-17 | 0.5 | 0.828 | 1 | 1 | 0.5 |
| weak_z_0.3 | joint_only | 0.023 | 0.023 | 0.0e+00 | 0.0e+00 | 0.023 | 0.0644 | 0.158 | 0.0659 | 0.15 |
| trine | joint_only | 0.5 | 0.5 | 5.6e-17 | 1.1e-16 | 0.5 | 1.41 | 1.5 | 0.459 | 0.5 |
| sic | joint_only | 0.5 | 0.5 | 1.1e-16 | 1.1e-16 | 0.333 | 1.89 | 1.79 | 0.311 | 0.5 |
| sequential_zx | joint_only | 0.75 | 0.75 | 0.0e+00 | 0.0e+00 | 0.5 | 2.83 | 2 | 1 | 0.5 |
| monitor_weak_z | joint_only | 0.0923 | 0.0923 | 1.6e-15 | 1.6e-15 | 0.0923 | 0.248 | 0.444 | 0.247 | 0.233 |
| continuous_dephasing | joint_only | 0.432 | 0.432 | 0.0e+00 | 0.0e+00 | 0.432 | 0.81 | 0.987 | 0 | 0 |
| local_mode_coupling | joint_only | 0.935 | 0.92 | 2.8e-17 | 8.3e-17 | 0.657 | 2.48 | 1.93 | 0 | 0 |

Holevo χ состояний Боба по всем действиям (макс. по времени): -4.4e-16

### partial/ideal

| действие | категория | d_full | d_ab | d_bob | TV Боба | readout | ΔCHSH | ΔI | rec_info | steering |
|---|---|---|---|---|---|---|---|---|---|---|
| idle | no_change | 0 | 0 | 0.0e+00 | 0.0e+00 | 0 | 0 | 0 | 0 | 0 |
| gate_x | joint_only | 1 | 1 | 0.0e+00 | 0.0e+00 | 1 | 0 | 0 | 0 | 0 |
| gate_h | joint_only | 0.866 | 0.866 | 6.9e-17 | 1.1e-16 | 0.707 | 0 | 0 | 0 | 0 |
| pulse_pi_x_square | joint_only | 1 | 1 | 1.3e-16 | 1.2e-16 | 1 | 4.44e-16 | 4.44e-16 | 0 | 0 |
| pulse_pi2_y_cosine | joint_only | 0.707 | 0.707 | 3.2e-16 | 3.5e-16 | 0.5 | 1.33e-15 | 8.88e-16 | 0 | 0 |
| pulse_pi_gauss_detuned | joint_only | 0.974 | 0.974 | 5.8e-16 | 5.7e-16 | 0.9 | 1.78e-15 | 2.44e-15 | 0 | 0 |
| channel_depolarizing_0.5 | joint_only | 0.323 | 0.323 | 1.4e-17 | 2.8e-17 | 0.25 | 1.22 | 0.943 | 0 | 0 |
| channel_amplitude_damping_0.7 | joint_only | 0.219 | 0.219 | 1.4e-17 | 2.8e-17 | 0.16 | 0.681 | 0.818 | 0 | 0 |
| channel_dephasing_0.5 | joint_only | 0.177 | 0.177 | 0.0e+00 | 0.0e+00 | 0.177 | 0.328 | 0.484 | 0 | 0 |
| channel_reset_0 | joint_only | 0.434 | 0.434 | 0.0e+00 | 0.0e+00 | 0.354 | 1.04 | 1.2 | 0 | 0 |
| measure_z | joint_only | 0.354 | 0.354 | 0.0e+00 | 0.0e+00 | 0.354 | 0.449 | 0.601 | 0.601 | 0.25 |
| measure_x | joint_only | 0.5 | 0.5 | 0.0e+00 | 0.0e+00 | 0.5 | 1.04 | 0.601 | 0.399 | 0.354 |
| measure_xz45 | joint_only | 0.433 | 0.433 | 0.0e+00 | 1.4e-17 | 0.354 | 0.717 | 0.601 | 0.45 | 0.306 |
| weak_z_0.3 | joint_only | 0.0163 | 0.0163 | 1.4e-17 | 2.8e-17 | 0.0163 | 0.037 | 0.0898 | 0.0332 | 0.075 |
| trine | joint_only | 0.405 | 0.405 | 1.6e-17 | 4.2e-17 | 0.354 | 1.22 | 0.917 | 0.355 | 0.304 |
| sic | joint_only | 0.43 | 0.43 | 8.4e-17 | 8.3e-17 | 0.333 | 1.63 | 1.08 | 0.18 | 0.32 |
| sequential_zx | joint_only | 0.645 | 0.645 | 0.0e+00 | 0.0e+00 | 0.5 | 2.45 | 1.2 | 0.601 | 0.25 |
| monitor_weak_z | joint_only | 0.0653 | 0.0653 | 3.4e-15 | 3.4e-15 | 0.0653 | 0.141 | 0.26 | 0.132 | 0.117 |
| continuous_dephasing | joint_only | 0.306 | 0.306 | 0.0e+00 | 0.0e+00 | 0.306 | 0.44 | 0.593 | 0 | 0 |
| local_mode_coupling | joint_only | 0.576 | 0.535 | 6.9e-17 | 8.3e-17 | 0.464 | 1.02 | 1.17 | 0 | 0 |

Holevo χ состояний Боба по всем действиям (макс. по времени): 1.1e-16

### werner/ideal

| действие | категория | d_full | d_ab | d_bob | TV Боба | readout | ΔCHSH | ΔI | rec_info | steering |
|---|---|---|---|---|---|---|---|---|---|---|
| idle | no_change | 0 | 0 | 0.0e+00 | 0.0e+00 | 0 | 0 | 0 | 0 | 0 |
| gate_x | joint_only | 0.8 | 0.8 | 0.0e+00 | 0.0e+00 | 0.8 | 0 | 0 | 0 | 0 |
| gate_h | joint_only | 0.8 | 0.8 | 5.6e-17 | 1.1e-16 | 0.8 | 0 | 2.22e-16 | 0 | 0 |
| pulse_pi_x_square | joint_only | 0.8 | 0.8 | 1.1e-16 | 1.1e-16 | 0.8 | 8.88e-16 | 1.11e-15 | 0 | 0 |
| pulse_pi2_y_cosine | joint_only | 0.566 | 0.566 | 2.2e-16 | 2.8e-16 | 0.4 | 8.88e-16 | 6.66e-16 | 0 | 0 |
| pulse_pi_gauss_detuned | joint_only | 0.799 | 0.799 | 5.5e-16 | 5.3e-16 | 0.764 | 8.88e-16 | 1.55e-15 | 0 | 0 |
| channel_depolarizing_0.5 | joint_only | 0.3 | 0.3 | 1.1e-16 | 1.1e-16 | 0.2 | 1.13 | 0.858 | 0 | 0 |
| channel_amplitude_damping_0.7 | joint_only | 0.427 | 0.427 | 2.8e-17 | 5.6e-17 | 0.35 | 1.02 | 0.763 | 0 | 0 |
| channel_dephasing_0.5 | joint_only | 0.2 | 0.2 | 0.0e+00 | 0.0e+00 | 0.2 | 0.474 | 0.489 | 0 | 0 |
| channel_reset_0 | joint_only | 0.722 | 0.722 | 0.0e+00 | 0.0e+00 | 0.5 | 2.26 | 1.15 | 0 | 0 |
| measure_z | joint_only | 0.4 | 0.4 | 0.0e+00 | 0.0e+00 | 0.4 | 0.663 | 0.621 | 0.531 | 0.4 |
| measure_x | joint_only | 0.4 | 0.4 | 0.0e+00 | 0.0e+00 | 0.4 | 0.663 | 0.621 | 0.531 | 0.4 |
| measure_xz45 | joint_only | 0.4 | 0.4 | 8.3e-17 | 1.4e-16 | 0.4 | 0.663 | 0.621 | 0.531 | 0.4 |
| weak_z_0.3 | joint_only | 0.0184 | 0.0184 | 5.6e-17 | 8.3e-17 | 0.0184 | 0.0515 | 0.0706 | 0.042 | 0.12 |
| trine | joint_only | 0.4 | 0.4 | 8.3e-17 | 1.4e-16 | 0.4 | 1.13 | 0.887 | 0.256 | 0.4 |
| sic | joint_only | 0.4 | 0.4 | 1.4e-16 | 1.4e-16 | 0.267 | 1.51 | 1.02 | 0.172 | 0.4 |
| sequential_zx | joint_only | 0.6 | 0.6 | 0.0e+00 | 0.0e+00 | 0.4 | 2.26 | 1.15 | 0.531 | 0.4 |
| monitor_weak_z | joint_only | 0.0739 | 0.0739 | 2.3e-15 | 2.3e-15 | 0.0739 | 0.198 | 0.242 | 0.15 | 0.187 |
| continuous_dephasing | joint_only | 0.346 | 0.346 | 0.0e+00 | 0.0e+00 | 0.346 | 0.648 | 0.612 | 0 | 0 |
| local_mode_coupling | joint_only | 0.817 | 0.797 | 8.3e-17 | 1.1e-16 | 0.526 | 1.98 | 1.11 | 0 | 0 |

Holevo χ состояний Боба по всем действиям (макс. по времени): -4.4e-16

### phi_plus/noisy

| действие | категория | d_full | d_ab | d_bob | TV Боба | readout | ΔCHSH | ΔI | rec_info | steering |
|---|---|---|---|---|---|---|---|---|---|---|
| idle | no_change | 0 | 0 | 0.0e+00 | 0.0e+00 | 0 | 0 | 0 | 0 | 0 |
| gate_x | joint_only | 0.856 | 0.856 | 2.2e-16 | 2.2e-16 | 0.856 | 0.515 | 0.0362 | 0 | 0 |
| gate_h | joint_only | 0.834 | 0.834 | 1.7e-16 | 2.2e-16 | 0.812 | 0.245 | 0.00514 | 0 | 0 |
| pulse_pi_x_square | joint_only | 0.637 | 0.637 | 1.7e-16 | 2.2e-16 | 0.636 | 0.504 | 0.0138 | 0 | 0 |
| pulse_pi2_y_cosine | joint_only | 0.448 | 0.448 | 2.3e-16 | 2.8e-16 | 0.339 | 0.235 | 0.00709 | 0 | 0 |
| pulse_pi_gauss_detuned | joint_only | 0.678 | 0.678 | 5.0e-16 | 5.0e-16 | 0.619 | 0.449 | 0.00768 | 0 | 0 |
| channel_depolarizing_0.5 | joint_only | 0.31 | 0.31 | 1.1e-16 | 1.4e-16 | 0.214 | 1.18 | 0.929 | 0 | 0 |
| channel_amplitude_damping_0.7 | joint_only | 0.411 | 0.411 | 1.7e-16 | 2.2e-16 | 0.329 | 1.1 | 0.841 | 0 | 0 |
| channel_dephasing_0.5 | joint_only | 0.203 | 0.203 | 1.7e-16 | 2.2e-16 | 0.203 | 0.465 | 0.485 | 0 | 0 |
| channel_reset_0 | joint_only | 0.704 | 0.704 | 8.3e-17 | 1.1e-16 | 0.47 | 2.17 | 1.24 | 0 | 0 |
| measure_z | joint_only | 0.406 | 0.406 | 1.4e-16 | 1.4e-16 | 0.406 | 0.648 | 0.618 | 0.625 | 0.425 |
| measure_x | joint_only | 0.428 | 0.428 | 1.4e-16 | 1.4e-16 | 0.428 | 0.735 | 0.69 | 0.55 | 0.406 |
| measure_xz45 | joint_only | 0.417 | 0.417 | 1.4e-16 | 1.4e-16 | 0.406 | 0.691 | 0.654 | 0.586 | 0.416 |
| weak_z_0.3 | joint_only | 0.0187 | 0.0187 | 1.1e-16 | 1.4e-16 | 0.0187 | 0.0508 | 0.0693 | 0.0479 | 0.128 |
| trine | joint_only | 0.412 | 0.412 | 1.4e-16 | 1.9e-16 | 0.406 | 1.18 | 0.948 | 0.299 | 0.416 |
| sic | joint_only | 0.413 | 0.413 | 1.9e-16 | 1.9e-16 | 0.285 | 1.57 | 1.1 | 0.201 | 0.412 |
| sequential_zx | joint_only | 0.517 | 0.517 | 1.7e-16 | 1.7e-16 | 0.406 | 1.99 | 0.85 | 0.625 | 0.425 |
| monitor_weak_z | joint_only | 0.0494 | 0.0494 | 1.1e-15 | 1.1e-15 | 0.0494 | 0.117 | 0.102 | 0.109 | 0.155 |
| continuous_dephasing | joint_only | 0.231 | 0.231 | 0.0e+00 | 0.0e+00 | 0.231 | 0.423 | 0.361 | 0 | 0 |
| local_mode_coupling | joint_only | 0.625 | 0.592 | 1.4e-16 | 1.4e-16 | 0.414 | 1.35 | 0.698 | 0 | 0 |

Holevo χ состояний Боба по всем действиям (макс. по времени): 2.2e-16

### partial/noisy

| действие | категория | d_full | d_ab | d_bob | TV Боба | readout | ΔCHSH | ΔI | rec_info | steering |
|---|---|---|---|---|---|---|---|---|---|---|
| idle | no_change | 0 | 0 | 0.0e+00 | 0.0e+00 | 0 | 0 | 0 | 0 | 0 |
| gate_x | joint_only | 0.958 | 0.958 | 7.6e-17 | 1.1e-16 | 0.958 | 1.18 | 0.0474 | 0 | 0 |
| gate_h | joint_only | 0.79 | 0.79 | 1.1e-16 | 1.4e-16 | 0.574 | 0.555 | 0.0442 | 0 | 0 |
| pulse_pi_x_square | joint_only | 0.845 | 0.845 | 1.0e-16 | 1.1e-16 | 0.844 | 1.06 | 0.0467 | 0 | 0 |
| pulse_pi2_y_cosine | joint_only | 0.594 | 0.594 | 3.3e-16 | 3.6e-16 | 0.436 | 0.505 | 0.0382 | 0 | 0 |
| pulse_pi_gauss_detuned | joint_only | 0.847 | 0.847 | 6.8e-16 | 6.8e-16 | 0.794 | 0.941 | 0.0463 | 0 | 0 |
| channel_depolarizing_0.5 | joint_only | 0.289 | 0.289 | 1.2e-16 | 1.7e-16 | 0.239 | 1.12 | 0.621 | 0 | 0 |
| channel_amplitude_damping_0.7 | joint_only | 0.187 | 0.187 | 6.2e-17 | 1.1e-16 | 0.13 | 0.511 | 0.552 | 0 | 0 |
| channel_dephasing_0.5 | joint_only | 0.144 | 0.144 | 5.6e-17 | 1.1e-16 | 0.144 | 0.234 | 0.289 | 0 | 0 |
| channel_reset_0 | joint_only | 0.364 | 0.364 | 7.6e-17 | 1.1e-16 | 0.287 | 0.763 | 0.806 | 0 | 0 |
| measure_z | joint_only | 0.287 | 0.287 | 1.1e-16 | 1.5e-16 | 0.287 | 0.318 | 0.37 | 0.436 | 0.213 |
| measure_x | joint_only | 0.479 | 0.479 | 1.2e-16 | 1.4e-16 | 0.479 | 1.19 | 0.454 | 0.253 | 0.287 |
| measure_xz45 | joint_only | 0.395 | 0.395 | 1.8e-16 | 2.2e-16 | 0.287 | 0.654 | 0.421 | 0.308 | 0.253 |
| weak_z_0.3 | joint_only | 0.0132 | 0.0132 | 2.2e-16 | 2.5e-16 | 0.0132 | 0.0267 | 0.0405 | 0.0261 | 0.0638 |
| trine | joint_only | 0.353 | 0.353 | 1.2e-16 | 1.7e-16 | 0.287 | 1.12 | 0.623 | 0.212 | 0.251 |
| sic | joint_only | 0.386 | 0.386 | 1.5e-16 | 1.7e-16 | 0.319 | 1.49 | 0.72 | 0.113 | 0.263 |
| sequential_zx | joint_only | 0.529 | 0.529 | 1.2e-16 | 1.7e-16 | 0.462 | 2.07 | 0.581 | 0.436 | 0.213 |
| monitor_weak_z | joint_only | 0.0349 | 0.0349 | 4.9e-16 | 5.1e-16 | 0.0349 | 0.0498 | 0.0599 | 0.0725 | 0.0776 |
| continuous_dephasing | joint_only | 0.164 | 0.164 | 0.0e+00 | 0.0e+00 | 0.164 | 0.19 | 0.214 | 0 | 0 |
| local_mode_coupling | joint_only | 0.352 | 0.32 | 6.9e-17 | 1.1e-16 | 0.261 | 0.453 | 0.488 | 0 | 0 |

Holevo χ состояний Боба по всем действиям (макс. по времени): 3.3e-16

### werner/noisy

| действие | категория | d_full | d_ab | d_bob | TV Боба | readout | ΔCHSH | ΔI | rec_info | steering |
|---|---|---|---|---|---|---|---|---|---|---|
| idle | no_change | 0 | 0 | 0.0e+00 | 0.0e+00 | 0 | 0 | 0 | 0 | 0 |
| gate_x | joint_only | 0.686 | 0.686 | 2.5e-16 | 3.3e-16 | 0.686 | 0.493 | 0.0155 | 0 | 0 |
| gate_h | joint_only | 0.668 | 0.668 | 2.5e-16 | 3.3e-16 | 0.65 | 0.225 | 0.00415 | 0 | 0 |
| pulse_pi_x_square | joint_only | 0.516 | 0.516 | 1.9e-16 | 2.5e-16 | 0.515 | 0.484 | 0.00545 | 0 | 0 |
| pulse_pi2_y_cosine | joint_only | 0.363 | 0.363 | 2.2e-16 | 2.8e-16 | 0.273 | 0.218 | 0.00525 | 0 | 0 |
| pulse_pi_gauss_detuned | joint_only | 0.547 | 0.547 | 4.2e-16 | 4.2e-16 | 0.5 | 0.429 | 0.002 | 0 | 0 |
| channel_depolarizing_0.5 | joint_only | 0.248 | 0.248 | 1.4e-16 | 1.4e-16 | 0.171 | 0.945 | 0.577 | 0 | 0 |
| channel_amplitude_damping_0.7 | joint_only | 0.385 | 0.385 | 1.4e-16 | 1.7e-16 | 0.329 | 0.883 | 0.528 | 0 | 0 |
| channel_dephasing_0.5 | joint_only | 0.162 | 0.162 | 5.6e-17 | 1.7e-16 | 0.162 | 0.372 | 0.319 | 0 | 0 |
| channel_reset_0 | joint_only | 0.636 | 0.636 | 1.4e-16 | 2.2e-16 | 0.47 | 1.7 | 0.781 | 0 | 0 |
| measure_z | joint_only | 0.325 | 0.325 | 1.7e-16 | 1.9e-16 | 0.325 | 0.518 | 0.411 | 0.37 | 0.34 |
| measure_x | joint_only | 0.343 | 0.343 | 1.7e-16 | 2.2e-16 | 0.343 | 0.59 | 0.45 | 0.33 | 0.325 |
| measure_xz45 | joint_only | 0.334 | 0.334 | 1.4e-16 | 2.2e-16 | 0.325 | 0.553 | 0.431 | 0.35 | 0.332 |
| weak_z_0.3 | joint_only | 0.015 | 0.015 | 1.5e-16 | 1.5e-16 | 0.015 | 0.0406 | 0.0425 | 0.0305 | 0.102 |
| trine | joint_only | 0.329 | 0.329 | 2.2e-16 | 2.5e-16 | 0.325 | 0.945 | 0.606 | 0.179 | 0.332 |
| sic | joint_only | 0.331 | 0.331 | 2.5e-16 | 3.3e-16 | 0.229 | 1.26 | 0.687 | 0.119 | 0.33 |
| sequential_zx | joint_only | 0.415 | 0.415 | 1.4e-16 | 1.7e-16 | 0.325 | 1.6 | 0.545 | 0.37 | 0.34 |
| monitor_weak_z | joint_only | 0.0395 | 0.0395 | 1.8e-15 | 1.9e-15 | 0.0395 | 0.0928 | 0.0674 | 0.0679 | 0.124 |
| continuous_dephasing | joint_only | 0.185 | 0.185 | 0.0e+00 | 0.0e+00 | 0.185 | 0.337 | 0.243 | 0 | 0 |
| local_mode_coupling | joint_only | 0.561 | 0.527 | 1.9e-16 | 2.5e-16 | 0.414 | 1 | 0.45 | 0 | 0 |

Holevo χ состояний Боба по всем действиям (макс. по времени): 3.3e-16

## E2 — интенсивность, длительность, форма, сила, время, порядок

| Ω | τ | θ | d_ab | \|sin θ/2\| | d_bob |
|---|---|---|---|---|---|
| 0.000 | 1 | 0.000 | 0.000000 | 0.000000 | 0.0e+00 |
| 0.785 | 1 | 0.785 | 0.382683 | 0.382683 | 5.6e-17 |
| 1.571 | 1 | 1.571 | 0.707107 | 0.707107 | 5.6e-17 |
| 2.356 | 1 | 2.356 | 0.923880 | 0.923880 | 8.4e-17 |
| 3.142 | 1 | 3.142 | 1.000000 | 1.000000 | 8.3e-17 |
| 3.927 | 1 | 3.927 | 0.923880 | 0.923880 | 5.7e-17 |
| 4.712 | 1 | 4.712 | 0.707107 | 0.707107 | 8.9e-17 |
| 5.498 | 1 | 5.498 | 0.382683 | 0.382683 | 8.3e-17 |
| 6.283 | 1 | 6.283 | 0.000000 | 0.000000 | 1.1e-16 |
| 3.142 | 0.25 | 0.785 | 0.382683 | 0.382683 | 5.6e-17 |
| 3.142 | 0.5 | 1.571 | 0.707107 | 0.707107 | 5.6e-17 |
| 3.142 | 1 | 3.142 | 1.000000 | 1.000000 | 8.3e-17 |
| 3.142 | 1.5 | 4.712 | 0.707107 | 0.707107 | 8.9e-17 |
| 3.142 | 2 | 6.283 | 0.000000 | 0.000000 | 1.1e-16 |

Равная площадь π/2, три формы × три длительности: detuning=0: макс. попарное d_ab = 1.26e-07; detuning=2: макс. попарное d_ab = 9.82e-01

| p дефазировки | CHSH_max | аналитика | согласованность | 1 − p |
|---|---|---|---|---|
| 0 | 2.828427 | 2.828427 | 1.000000 | 1.000000 |
| 0.25 | 2.500000 | 2.500000 | 0.750000 | 0.750000 |
| 0.5 | 2.236068 | 2.236068 | 0.500000 | 0.500000 |
| 0.75 | 2.061553 | 2.061553 | 0.250000 | 0.250000 |
| 1 | 2.000000 | 2.000000 | 0.000000 | 0.000000 |

Время измерения (шум T1/T2): ось z: разброс конечных ρ_AB = 1.39e-16, d_ab к idle = 0.094, 0.094, 0.094, 0.094, 0.094; ось x: разброс конечных ρ_AB = 1.28e-01, d_ab к idle = 0.142, 0.147, 0.159, 0.184, 0.212

Порядок операций: H,measure_z: d_ab = 0.5, d_bob = 0.0e+00; amplitude_damping,X: d_ab = 0.7, d_bob = 0.0e+00; depolarizing,dephasing: d_ab = 4.16e-17, d_bob = 5.6e-17; measure_x,measure_z: d_ab = 0, d_bob = 0.0e+00

## E3 — ось и тип измерения Боба

Измерений в каталоге: 70. Максимальная TV по всем действиям: phi_plus: 1.2e-15; partial: 6.8e-16

Коррелятор a·T·b (Φ⁺): макс. ошибка 4.4e-16 на 280 парах осей.

Собственное предшествующее X-измерение Боба: d_bob = 0.380 (observer_own_action).

B → A: макс. изменение состояния/статистики Алисы = 1.2e-15.

## E4 — память и время

Процесс кубита Алисы: pseudomode: память 0.188 бит, причинный разрыв 0.00943; markov: память 3.55e-15 бит, причинный разрыв 0

| вариант | макс. D(Υ_B(выбор), Υ_B(idle)) | память Боба (мин–макс) | нелокальные элементы |
|---|---|---|---|
| separate | 3.56e-16 | 0.0150–0.0150 | — |
| exchange_xy | 2.48e-01 | 0.1665–0.5424 | exchange_xy(0.5) A-B |
| shared_mode | 2.03e-01 | 0.2284–0.4854 | shared_mode(1, 0.5) |

Обратный поток информации в совместном состоянии (приватная псевдомода Алисы): measure_z: BLP(d_ab) = 0.0163, макс. d_bob = 5.3e-16; measure_x: BLP(d_ab) = 0.00878, макс. d_bob = 6.7e-16; gate_x: BLP(d_ab) = 0.0176, макс. d_bob = 6.2e-16; pulse_pi_x_square: BLP(d_ab) = 0, макс. d_bob = 4.7e-16; channel_reset_0: BLP(d_ab) = 0.0281, макс. d_bob = 3.5e-16

Post hoc (не предсказание): то же до t = 30: measure_z: BLP = 0.0213, макс. d_bob = 1.2e-15; measure_x: BLP = 0.0105, макс. d_bob = 6.7e-16; gate_x: BLP = 0.0211, макс. d_bob = 6.2e-16; pulse_pi_x_square: BLP = 0.02, макс. d_bob = 6.7e-16; channel_reset_0: BLP = 0.071, макс. d_bob = 1.2e-15

## E5 — контроли

Произведение состояний: marginals_of_partial: макс(d_bob, ΔI, rec_info) = 2.2e-15; marginals_of_werner: макс(d_bob, ΔI, rec_info) = 2.3e-15; generic_pure_product: макс(d_bob, ΔI, rec_info) = 2.8e-15

Зеркало (то же действие делает Боб): мин. d_bob по не-idle действиям = 0.0188

| связь | состояние | макс. d_bob | действие с макс. d_bob | помечено |
|---|---|---|---|---|
| zz | phi_plus | 0.215 | pulse_pi2_y_cosine | да |
| zz | generic_product | 0.356 | pulse_pi_x_square | да |
| xy | phi_plus | 0.238 | channel_reset_0 | да |
| xy | generic_product | 0.385 | gate_x | да |
| heisenberg | phi_plus | 0.333 | channel_reset_0 | да |
| heisenberg | generic_product | 0.388 | channel_reset_0 | да |
| shared_mode | phi_plus | 0.241 | pulse_pi_x_square | да |
| shared_mode | generic_product | 0.364 | pulse_pi_x_square | да |

Численный контроль: шаг 0.01 → 0.0025: макс. изменение d_ab = 1.5e-05, d_bob = 1.1e-15.

## E6 — Монте-Карло и декодеры v1 (MF, KH)

| состояние / условие | точная TV Боба | AUC MF | AUC KH | AUC маргинала | TOST ±δ (MF) | AUC mf_energy (post hoc) |
|---|---|---|---|---|---|---|
| phi_plus/measure_z_vs_x | 0.0e+00 | 0.5152 | 0.5148 | 0.5076 | да | 0.4996 |
| phi_plus/pulse_vs_idle | 2.2e-16 | 0.5049 | 0.5048 | 0.4773 | да | 0.5057 |
| phi_plus/reset_vs_idle | 0.0e+00 | 0.4818 | 0.4822 | 0.5079 | да | 0.5112 |
| phi_plus/local_mode_vs_idle | 0.0e+00 | 0.5103 | 0.5097 | 0.5190 | да | 0.5306 |
| phi_plus/monitor_vs_idle | 4.4e-16 | 0.5000 | 0.4986 | 0.5053 | да | 0.5050 |
| phi_plus/POSITIVE_coupling_xy_pulse_vs_idle | 8.7e-02 | 0.3090 | 0.3096 | 0.4748 | нет | 0.6108 |
| partial/measure_z_vs_x | 0.0e+00 | 0.4969 | 0.4975 | 0.4902 | да | 0.5221 |
| partial/pulse_vs_idle | 1.1e-16 | 0.5069 | 0.5083 | 0.4748 | да | 0.5205 |
| partial/reset_vs_idle | 0.0e+00 | 0.5001 | 0.5003 | 0.4900 | да | 0.5172 |
| partial/local_mode_vs_idle | 0.0e+00 | 0.5098 | 0.5108 | 0.4874 | да | 0.5309 |
| partial/monitor_vs_idle | 6.7e-16 | 0.5167 | 0.5173 | 0.4948 | да | 0.5196 |
| partial/POSITIVE_coupling_xy_pulse_vs_idle | 1.4e-01 | 0.0971 | 0.0966 | 0.5045 | нет | 0.8065 |

Мин. Holm-p AUC локальных условий: 1; мин. Holm-p χ² согласия выборки с точным законом: 0.95.

