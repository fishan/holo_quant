# QHKC: тесты

```bash
python -m pytest tests/test_qhkc_model.py tests/test_qhkc_pipeline.py     # 35 тестов, ~30 с
python -m pytest tests/test_qhkc_key_holocube.py                          # 26 тестов KH-v1, ~10 с
python -m pytest                                                          # весь набор ветки: 466 (405 этапов 1–4 + 61 QHKC)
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

## `tests/test_qhkc_key_holocube.py` — ключевой HoloCube KH-v1 (26)

| Тест | Что доказывает |
|---|---|
| `test_keys_are_reproducible_and_untouched_by_decoders` | ключи воспроизводимы из `key_seed`; построение и работа декодеров их не меняют |
| `test_codebook_is_deterministic_data_and_key_independent` | кодовая книга детерминирована, не зависит от ключей; случайная квазиортогональна; ортогональная — точно (Грам = D·I); ограничение D ≥ nb L |
| `test_configuration_is_validated_and_immutable` | недопустимые параметры отвергаются; конфигурация неизменяема; общая кодовая книга должна совпадать с конфигурацией |
| `test_memory_is_exactly_the_two_key_holograms_and_never_changes` | H_k = явная сумма Σ K_k(p) φ(β, p); прототип = H_k/\|H_k\|; по одному элементу в кубе; нет `fit` / `train`; отпечаток памяти не меняется при декодировании |
| `test_record_hologram_is_the_explicit_superposition_of_bobs_events` | R = Σ_i b_i φ(β_i, slot_i mod L) (явная сумма по событиям) |
| `test_similarity_formulas_decision_and_margin` | S_k обеих формул, ΔS, символ, отступ, n |
| `test_orthogonal_codebook_inner_read_out_is_the_matched_filter_exactly` | ортогональная книга + `inner`: S_0, S_1, ΔS = MF (≤ 10⁻¹²) |
| `test_orthogonal_codebook_correlation_read_out_is_a_positive_rescaling_of_the_matched_filter` | ΔS = n ΔS_MF / (\|c\| √(nb L)); те же решения |
| `test_random_codebook_inner_read_out_is_matched_filter_plus_codebook_crosstalk` | S_k = MF + Re(cᵀ E κ_k)/(D n) с явной матрицей Грама; помеха ≠ 0 |
| `test_the_keys_are_what_the_decoder_uses` | переставленные ключи дают ровно −ΔS; ложные ключи дают другое; сильный сигнал читается |
| `test_decoder_accepts_only_bobs_view_and_the_agreed_catalog` | `SeriesRecord`, `HiddenRecord`, dict, массив → `LeakageError`; чужой каталог базисов → `ValueError`; исходы не ±1 отвергает `BobView` |
| `test_empty_record_and_ties` | пустая запись: S = 0, `tie`, `valid = False`; ничья MF при ΔS = 0; допуск ничьей KH |
| `test_partial_accumulation_reset_checkpoints_and_frames` | накопление по частям = целое; сброс; контрольные точки = префиксы; `frames` = покадровое декодирование |
| `test_batches_order_chunks_and_reproducibility` | побитовая воспроизводимость; независимость от порядка, батча и деления на блоки по 256 |
| `test_key_decoder_passes_the_leakage_audit` | импорты, встроенные функции, сигнатуры, `audit_key_decoder` — без замечаний |
| `test_leakage_detectors_catch_cheating_key_decoders` | детекторы ловят запрещённый импорт, `open`, параметр-метку, метод `fit`, чтение флага `synthetic`, обучение памяти на данных |
| `test_exact_law_of_the_key_decoder_output_does_not_depend_on_alice[3]` | точный закон выхода KH одинаков при C0 / C1 / C2 / chip± (TV < 10⁻¹²): 3 семейства и модели |
| `test_planted_signal_has_the_declared_magnitude_and_eps_zero_changes_nothing` | ε = 0 ничего не меняет; вписывание только в активные слоты; E[b′ K] ≈ ε |
| `test_strong_planted_signal_is_detected_by_both_decoders` | при ε = 0.3 MF и KH: AUC = 1, все решения верны |
| `test_paired_comparison_statistics` | DeLong = AUC; SD DeLong ≈ бутстреп; одинаковые оценки → ΔAUC = 0, эквивалентность; McNemar на известных данных; матрица ошибок, ROC, d′ |
| `test_kh_runner_end_to_end_and_refuses_to_overwrite` | малый прогон раннера: целостность, аудит, точная TV, эффективность ортогональной книги = 1, позитивный контроль, ключевые контроли, семейства Holm; повторная запись отвергается |
| `test_kh_runner_refuses_reserved_and_foreign_seeds` | seeds 20261125, 20261130, 5100, 5200, 42 отвергаются |
| `test_kh_configuration_is_exploratory_and_writes_to_its_own_directory` | конфигурация exploratory, свои seeds, свой каталог, предсказания записаны |
| `test_previous_qhkc_artifacts_are_not_modified` | файлы `reports/QHKC_exploratory_s5101` побайтно совпадают с c864690 |

## Что тесты не доказывают

- Тесты проверяют корректность стандартной модели и честность конвейера. Ничего о природе за пределами
  модели они не доказывают ([LIMITATIONS.md](LIMITATIONS.md)).
- Точная проверка охватывает 4–6 слотов (перечисление растёт экспоненциально). Для длинных серий её заменяет
  доказательство ([MATH_MODEL.md §5](MATH_MODEL.md)) и статистика E1.
