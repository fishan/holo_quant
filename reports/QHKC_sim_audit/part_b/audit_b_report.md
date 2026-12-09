# QHKC-sim — аудит, часть B: проверки перед публикацией (исследовательский прогон)

Конфигурация `configs/qhkc_sim_audit_b.json` (sha256 `ff1421ce5ab9079e…`), коммит `b3d0dd6`, время 113 с.

## Предсказания (записаны до прогона)

| ID | Что | Итог | Значения |
|---|---|---|---|
| AB2 | AU6 packages on disk | подтверждено | packages = 20; names_opaque = да; distinct_public_meta = 1; distinct_bob_structures = 1; files_with_hidden_meta = 20; manifests_listing_hidden_arrays = 20; npz_with_hidden_arrays = 20; api_hidden_meta_returned = 0; api_non_bob_entries = 0 |
| AB3 | Bob's generator, distributions | подтверждено | local_min_holm_p = 1; n_local_tests = 39; max_abs_z = 2.31; positive_detected = да; bob_first_independent_of_source = да; joint_v1_depends_on_source = да |
| AB4 | S6 rerun, split packages (v3) | подтверждено | public_dir_clean = да; local_min_holm_p = 0.187; max_abs_auc_difference = 0.00576 |

## B1 — POST HOC к AU7 (без предсказания; AU7 остаётся неподтверждённым)

| условие E6 | положит. контроль | точный TV Боба | серий Боба, совпавших с прогоном «Алиса всегда одинакова» |
|---|---|---|---|
| phi_plus/measure_z_vs_x | нет | 0.0e+00 | 2000 / 2000 |
| phi_plus/pulse_vs_idle | нет | 2.2e-16 | 2000 / 2000 |
| phi_plus/reset_vs_idle | нет | 0.0e+00 | 2000 / 2000 |
| phi_plus/local_mode_vs_idle | нет | 0.0e+00 | 2000 / 2000 |
| phi_plus/monitor_vs_idle | нет | 4.4e-16 | 2000 / 2000 |
| phi_plus/POSITIVE_coupling_xy_pulse_vs_idle | да | 8.7e-02 | 1009 / 2000 |
| partial/measure_z_vs_x | нет | 0.0e+00 | 2000 / 2000 |
| partial/pulse_vs_idle | нет | 1.1e-16 | 2000 / 2000 |
| partial/reset_vs_idle | нет | 0.0e+00 | 2000 / 2000 |
| partial/local_mode_vs_idle | нет | 0.0e+00 | 2000 / 2000 |
| partial/monitor_vs_idle | нет | 6.7e-16 | 2000 / 2000 |
| partial/POSITIVE_coupling_xy_pulse_vs_idle | да | 1.4e-01 | 1000 / 2000 |

## B2 — пакеты AU6 на диске

| что видит аналитик с доступом к файлам | значение |
|---|---|
| packages | 20 |
| names_opaque | да |
| distinct_public_meta | 1 |
| distinct_bob_structures | 1 |
| files_with_hidden_meta | 20 |
| manifests_listing_hidden_arrays | 20 |
| npz_with_hidden_arrays | 20 |
| hidden_keys_in_public_part | — |
| api_hidden_meta_returned | 0 |
| api_non_bob_entries | 0 |

## B3 — генератор Боба: распределения при независимой случайности

| условие | точный TV | p однородности (X, Y, Z) | max \|z\| к точному | не зависит от потока source: bob_first / joint_v1 |
|---|---|---|---|---|
| E6/phi_plus/measure_z_vs_x | 0.0e+00 | 0.724, 0.787, 0.665 | 0.68 | да / нет |
| E6/phi_plus/pulse_vs_idle | 2.2e-16 | 0.297, 0.711, 0.333 | 1.05 | да / нет |
| E6/phi_plus/reset_vs_idle | 0.0e+00 | 0.917, 0.887, 0.562 | 0.83 | да / нет |
| E6/phi_plus/local_mode_vs_idle | 0.0e+00 | 0.435, 0.563, 0.354 | 1.01 | да / нет |
| E6/phi_plus/monitor_vs_idle | 4.4e-16 | 0.493, 0.757, 0.941 | 1.31 | да / нет |
| E6/phi_plus/POSITIVE_coupling_xy_pulse_vs_idle | 8.7e-02 | 2.31e-80, 0.492, 0.0106 | 1.48 | да / нет |
| E6/partial/measure_z_vs_x | 0.0e+00 | 0.282, 0.551, 0.312 | 1.37 | да / нет |
| E6/partial/pulse_vs_idle | 1.1e-16 | 0.298, 0.506, 0.223 | 1.44 | да / нет |
| E6/partial/reset_vs_idle | 0.0e+00 | 0.289, 0.863, 0.928 | 1.83 | да / нет |
| E6/partial/local_mode_vs_idle | 0.0e+00 | 0.314, 0.528, 0.212 | 1.57 | да / нет |
| E6/partial/monitor_vs_idle | 6.7e-16 | 0.654, 0.807, 0.719 | 2.04 | да / нет |
| E6/partial/POSITIVE_coupling_xy_pulse_vs_idle | 1.4e-01 | 1.01e-144, 0.994, 0 | 1.37 | да / нет |
| S6/phi_plus__measure_z_vs_measure_x | 0.0e+00 | 0.576, 0.196, 0.544 | 2.31 | да / нет |
| S6/partial__pulse_pi2_y_cosine_vs_idle | 1.1e-16 | 0.562, 0.0339, 0.985 | 1.67 | да / нет |
| S6/partial__local_mode_coupling_vs_idle | 0.0e+00 | 0.431, 0.38, 0.774 | 1.48 | да / нет |
| S6/partial__pulse_pi_x_square_vs_idle__coupling_xy | 1.4e-01 | 2.74e-155, 0.092, 0 | 1.66 | да / нет |

## B4 — повтор S6 с раздельными пакетами (формат v3)

| условие | AUC Vectron | AUC MF |
|---|---|---|
| phi_plus__measure_z_vs_measure_x | 0.5278 | 0.5275 |
| partial__local_mode_coupling_vs_idle | 0.4954 | 0.4999 |
| partial__pulse_pi2_y_cosine_vs_idle | 0.4841 | 0.4854 |
| partial__pulse_pi_x_square_vs_idle__coupling_xy | 0.1111 | 0.1054 |

Открытый каталог (что видит Боб): packages = 20; names_opaque = да; distinct_public_meta = 1; distinct_bob_structures = 1; files_with_hidden_meta = 0; manifests_listing_hidden_arrays = 0; npz_with_hidden_arrays = 0; hidden_keys_in_public_part = —; api_hidden_meta_returned = 0; api_non_bob_entries = 0
