# QHKC: архитектура

## 1. Модули (`src/holo_quant/qhkc/`)

| Модуль | Роль | Кто видит |
|---|---|---|
| `keys.py` | ключи K0 / K1: SHA-256 → PCG64, баланс, предел взаимной корреляции | обе стороны (договорённость) |
| `operations.py` | источники, инструменты Алисы (`ALICE_FAMILIES`), измерения Боба, `SENSITIVITY_FAMILIES` (кубит Боба, только контроль) | симулятор |
| `view.py` | `BobView` (запись Боба), `Protocol` (ключи, длина серии, каталог базисов), `require_view`, `LeakageError` | **единственный вход декодеров** |
| `model.py` | программы сценариев C0–C5 (`AliceProgram`), `PhysicsConfig`, симуляторы `pair_stream` / `register`, разделение `SeriesRecord = (bob, hidden)` | симулятор |
| `exact.py` | точное перечисление историй, проверка no-signalling, совместный закон | анализ модели |
| `decoders.py` | локальные декодеры Боба: matched filter, альтернативы, логистический, HoloCube на профиле классов (обучаемый), CUSUM, кадры | Боб |
| `key_holocube.py` | **KH-v1**: ключевой HoloCube-декодер — кодовая книга φ(β, p), голограммы ключей H_0 / H_1 в двух кубах, запись R, S_k, ΔS; накопление, сброс, кадры ([KEY_HOLOCUBE.md](KEY_HOLOCUBE.md)) | Боб |
| `controls.py` | позитивный (синтетический), отрицательные, оракул (данные Алисы) | аналитик |
| `leakage.py` | аудит утечек | аналитик |
| `stats.py` | AUC, интервалы, TOST, Holm, Wilson, биномиальный тест | аналитик |
| `experiments.py` | exploratory-раннер: блоки X, L, E1, P/N, S, J, E3, E4; отчёт | аналитик |
| `key_holocube_experiment.py` | раннер KH-v1 (`configs/qhkc_key_holocube_v1.json`): блоки A, X, N, P, S, K; парное сравнение KH и MF; провенанс | аналитик |
| `__main__.py` | CLI `python -m holo_quant.qhkc` | — |

## 2. Поток данных

```
 keys.make_keys ──► Protocol(keys, n_slots, bases) ─────────────────────────────┐
                                                                                 │
 model.program_* ──► AliceProgram (HIDDEN) ─┐                                    │
 PhysicsConfig ─────────────────────────────┼──► model.simulate ──► SeriesRecord │
 RngStreams(seed).child(path) ──────────────┘                       │       │    │
                                                                    │       │    │
                                    hidden: program, instrument,    │       └─► BobView (slot, basis, outcome)
                                    alice_outcome, config ◄─────────┘                │
                                         │                                            ▼
                                         └─► controls.two_party_scores (ORACLE)   decoders.* (BobView + Protocol only)
                                         └─► controls.plant_signal (SYNTHETIC) ──►    │
                                                                                       ▼
                                                                       stats.auc_summary / rate_summary / holm
```

Граница проходит в `model.simulate`. Всё, чего у Боба нет, попадает в `SeriesRecord.hidden`. Декодеры принимают
только `BobView`; это проверяет `require_view` (тип) и `leakage.audit_*` (поля, импорты, сигнатуры,
инвариантность) — см. [LEAKAGE_AUDIT.md](LEAKAGE_AUDIT.md).

## 3. Переиспользование инфраструктуры этапов 1–4 (без изменений)

| Что | Откуда | Для чего |
|---|---|---|
| `embed`, `partial_trace`, `I2`, `SX/SY/SZ`, `CDTYPE` | `holo_quant.quantum.linalg` | супероператоры, ρ_B |
| `rotation` | `quantum.gates` | семейство rotation |
| `dephasing`, `amplitude_damping` | `quantum.channels` | семейства каналов |
| `MeasurementBasis` | `quantum.bases` | проекторы X / Y / Z |
| `BellSource`, `QuantumState` | `quantum.sources`, `quantum.state` | источники, валидация ρ, сверка `joint_table` |
| `RngStreams` | `holo_quant.rng` | именованные независимые потоки |
| `roc_auc`, `auc_standard_error`, `mann_whitney_pvalue`, `null_auc_se`, `holm_adjust`, `tost_equivalent`, `wilson_interval` | `holo_quant.analysis` | статистика |
| `CubePair`, `HolographicConfig` | `holo_quant.holographic.pair`, `holo_quant.config` | декодер HoloCube (FHRR) |
| `to_jsonable` | `holo_quant.config` | сериализация результатов |

QHKC ничего из этого не меняет. Ни один модуль этапов 1–4 не импортирует QHKC.

## 4. Изоляция

- **Git.** Ветка `qhkc-binary-key-experiment` от `main` (1d03a60). Линия этапа 6: ветка `stage6-prereg-v0.3` и
  тег `stage6-v0.3-agreed` → 225c122 (не изменены). QHKC добавляет только новые пути:
  - `src/holo_quant/qhkc/`
  - `tests/test_qhkc_*.py`
  - `docs/qhkc/`
  - `scripts/qhkc_*.py`
  - `reports/QHKC_*`
- **Этап 4.** Три контрольных файла (`preregistration.yaml`, `preregistration.lock.json`,
  `reports/E_decoding_s20261125_30e20845/decoding_report.json`) не тронуты; SHA-256 проверяет тест.
- **Seeds.** Собственный диапазон 5101–5199. Подтверждающие seeds этапов 4 и 6 и всё вне диапазона отвергаются
  конструктором `Runner`.
- **Нет предрегистрации, lock-файла, заморозки, подтверждающего прогона.** В пакете нет кода, который
  создавал бы lock.

## 5. Производительность (exploratory-прогон seed 5101, один процесс)

| Блок | Время |
|---|---|
| X (108 точных проверок, 6 слотов, 34 560 историй) | 56 с |
| E1 (16 конфигураций, 2 контраста) | 472 с, из них регистр ≈ 350 с |
| остальные блоки | < 40 с |
| итого | 567 с (первый прогон), 524 с (повтор) |

Скорость симуляторов:
- `pair_stream` (векторизован): ≈ 8 мс на серию 4096 слотов;
- `register` (последовательный, супероператоры 16×16): ≈ 0.3 с на серию 4096 слотов.
