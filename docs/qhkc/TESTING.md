# QHKC: тесты

```bash
python -m pytest tests/test_qhkc_model.py tests/test_qhkc_pipeline.py     # 35 тестов, ~30 с
python -m pytest                                                          # весь набор ветки: 440 (405 этапов 1–4 + 35 QHKC)
```

## `tests/test_qhkc_model.py` — физика (22)

| Тест | Что доказывает |
|---|---|
| `test_keys_are_reproducible_independent_and_balanced` | ключи воспроизводимы, сбалансированы, только для чтения; \|⟨K0, K1⟩\| ≤ 2/√L; по 200 key_seed взаимная корреляция центрирована, SD ≈ 1/√L |
| `test_alice_instruments_are_local_trace_preserving_and_separate_from_sensitivity_controls` | все инструменты Алисы на кубите 0 и сохраняют след; семейства чувствительности на кубите 1 и Алисе недоступны; слабое с η = 1 совпадает с проективным; ⟨Z_B⟩ частичного источника = cos 2α |
| `test_joint_table_matches_the_stage1_quantum_core` | `joint_table` совпадает с `QuantumState.joint_probabilities` этапа 1 (независимая реализация) |
| `test_programs_of_the_scenarios` | программы C0–C5: активность, чипы, окна, проверка входа |
| `test_pair_stream_reproduces_bell_correlations_and_bob_marginals` | Φ⁺: Z–Z полностью коррелированы, X–Z не коррелированы, маргинал Боба 1/2 |
| `test_bob_frequencies_do_not_depend_on_alice_statistically[6 семейств]` | для каждой ячейки (инструмент, базис) и обоих порядков частота Боба = Tr(ρ_B Π₊), источник частичный |
| `test_register_back_action_of_bob_measurements` | проективный коллапс сохраняется; слабый мониторинг очищает кубит Боба; перезарядка возвращает 1/2 |
| `test_register_with_refresh_1_equals_the_pair_stream_exactly` | регистр с перезарядкой 1 = поток пар (точно, 10⁻¹²) |
| `test_exact_no_signalling_for_every_family_model_order_and_source[6]` | TV закона Боба < 10⁻¹² для 3 источников × 3 моделей × 2 порядков; сдвиг ρ_B < 10⁻¹²; сумма вероятностей 1 |
| `test_the_key_is_imprinted_in_the_joint_law_only` | совместный закон chip+ / chip− различается (TV > 0.05), закон Боба нет |
| `test_the_checker_detects_an_operation_on_bobs_qubit` | операция на кубите Боба даёт TV > 0.01: проверка не слепа |
| `test_tv_and_marginal_helpers` | вспомогательные функции |

## `tests/test_qhkc_pipeline.py` — конвейер, контроли, изоляция (13)

| Тест | Что доказывает |
|---|---|
| `test_matched_filter_formula_on_a_hand_built_view` | формула S_k, ΔS и покадрового декодирования на построенной вручную записи |
| `test_decoders_accept_only_bobs_view` | `SeriesRecord`, `HiddenRecord`, dict отвергаются (`LeakageError`) |
| `test_cusum_is_the_recursive_definition` | векторизованный CUSUM = рекурсия |
| `test_strong_planted_signal_is_decoded_onset_found_and_frames_read` | на сильном вписанном сигнале кадры читаются > 95 %; начало и конец оцениваются точнее 60 слотов |
| `test_supervised_baselines_learn_a_planted_signal_and_nothing_from_physics` | логистический и HoloCube учатся на ε = 0.15 (AUC ≥ 0.9) и ничего не находят при ε = 0 |
| `test_controls_do_what_they_claim` | вписывание трогает только активные слоты; ложные ключи ортогональны (≤ 4/L); перемешивание сохраняет состав кадра; оракул даёт T ≈ 1/2 и ⟨K0, K1⟩/2 |
| `test_leakage_audit_passes_and_its_detectors_work` | аудит пройден (3 семейства + регистр); детекторы ловят запрещённые массивы, импорты, `open`, `eval` |
| `test_bob_outcomes_are_bitwise_identical_for_c0_c1_c2_with_common_randomness` | общая случайность: побитовое равенство исходов Боба (4 семейства) при различных исходах Алисы |
| `test_statistics_helpers` | AUC, p, TOST, Уилсон, биномиальный тест на известных данных |
| `test_runner_refuses_confirmatory_and_foreign_seeds` | seeds 20261125, 20261130 (этапы 4 и 6), 9107 (dev этапа 6), 42 отвергаются |
| `test_quick_exploratory_run_end_to_end` | малый полный прогон: точная TV < 10⁻¹², аудит, позитивный контроль > 0.95, отрицательные ≈ 1/2, оракул > 0.9, чувствительность, размер семейства Holm |
| `test_stage4_files_are_unchanged` | SHA-256 трёх контрольных файлов этапа 4 |
| `test_stage6_line_is_preserved_and_qhkc_only_adds_files` | тег `stage6-v0.3-agreed` → 225c122; все изменения относительно 1d03a60 лежат в путях QHKC |

## Что тесты не доказывают

- Тесты проверяют корректность стандартной модели и честность конвейера. Ничего о природе за пределами
  модели они не доказывают ([LIMITATIONS.md](LIMITATIONS.md)).
- Точная проверка охватывает 4–6 слотов (перечисление растёт экспоненциально). Для длинных серий её заменяет
  доказательство ([MATH_MODEL.md §5](MATH_MODEL.md)) и статистика E1.
