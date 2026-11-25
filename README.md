# holo_quant — Quantum Holographic Communication

Исследовательская система: моделирование запутанных пар (Φ⁺ и другие состояния Белла), локальных операций Алисы, измерений Боба и шума, и голографическое декодирование данных Боба двумя независимыми HoloCube (16384, HRR + FFT + фаза).

**Результат предрегистрированного запуска** (`E_decoding_s20261125_30e20845`):
- **сигнала нет**: выбор Алисы не декодируется из данных Боба ни кубами, ни оптимальным классическим декодером; для всех 11 контрастов AUC эквивалентен 0.5 (|AUC − 0.5| < 0.05);
- тот же конвейер обнаруживает искусственную утечку 0.5 % на пару;
- кубы достигают классического оптимума (эффективность 0.97), но не превосходят его.

Отчёт: [reports/E_decoding_s20261125_30e20845/decoding_report.md](reports/E_decoding_s20261125_30e20845/decoding_report.md); подробности — в [docs/ARCHITECTURE.md §11.6](docs/ARCHITECTURE.md).

Главный принцип: HoloCube получает только то, что реально доступно Бобу. Отрицательный результат — тоже полноценный научный результат. Подробности — в [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Статус

| Этап | Содержание | Статус |
|---|---|---|
| 1 | Quantum Core, классические LHV-модели, валидация, сырые данные A–D | готов |
| 2 | Кодирование окон наблюдений Боба → 16384 (8 блоков: raw, centered, stats, basis_hist, spectrum, phase, hrr_seq, hrr_bag) | готов |
| 3 | HoloEngine (бэкенды fhrr / hrr / vectron), HoloCube, CubePair (ΔR = R0 − R1) с контролями | готов |
| 4 | Предрегистрация, декодирование E0–E4, базовые декодеры, перестановочные тесты, TOST, чувствительность ε(N), отчёты | готов |

## Быстрый старт

```bash
pip install -e ".[dev,analysis]"      # или просто: numpy, scipy, pytest
python -m pytest                      # 405 тестов, ~50 с
PYTHONPATH=src python scripts/dev_cube_check.py                # AUC кубов на dev-сериях (~1.5 мин)
python -m holo_quant run all          # A, B, C, D с seed 42 → datasets/
python -m holo_quant run A --pairs 100000 --design blocks --block-size 250
python -m holo_quant run B --engine causal --seed 7
python -m holo_quant run A B --design blocks --encode          # + векторы 16384 → datasets/encoded/
python -m holo_quant encode datasets/raw/<run_id> --series all --preset hrr
python -m holo_quant prereg status                             # статус предрегистрации (frozen / изменена)
python -m holo_quant decode                                    # подтверждающий запуск E0–E4 (~25 мин)
python -m holo_quant decode --quick 40 40 --families E2_positive_controls   # разведочный, другие сиды
python -m holo_quant report datasets/results/<E_decoding_run_id>         # пересобрать отчёт и графики
```

Без установки пакета: `PYTHONPATH=src python -m holo_quant run all`. Pytest находит пакет сам, через `pythonpath` в `pyproject.toml`.

## Результаты

- `datasets/raw/<run_id>/` — наблюдения Боба, скрытые метки и диагностика в отдельных файлах, плюс `manifest.json` с хешами.
- `datasets/results/<run_id>/experiment_report.json` и `validation_report.json`.
- `datasets/encoded/<run_id>/<series>/quantum_vectors.npz` + `encoding_manifest.json`. Они строятся только из файла наблюдений Боба.
- `datasets/results/E_decoding_<...>/decoding_report.md` (+ `.json`, `figures/`, `scores/`, `labels/`) — отчёт этапа 4; итог по правилам [предрегистрации](preregistration.yaml).

`run_id` включает эксперимент, seed и хеш конфигурации. Тот же seed даёт побитно те же данные.
