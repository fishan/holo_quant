# QHKC: воспроизводимость

## Seeds

| Назначение | Значения |
|---|---|
| exploratory QHKC | 5101–5199 (`experiments.EXPLORATORY_SEEDS`) |
| основной прогон | 5101 |
| повторы контролей | 5102–5106 (`scripts/qhkc_replicate_controls.py`) |
| калибровка нуля | 5107 (`scripts/qhkc_null_calibration.py`) |
| разработка (QUICK, тесты) | 5110–5113, 5198, 5199 |
| ключи | `key_seed` 1 (основные), 1001 (ложные) |
| кодовая книга HoloCube | `codebook_seed` 11 |
| **запрещены** | 20261125–20261128, 20261130 (подтверждающие этапов 4 и 6), всё вне 5101–5199 (в том числе dev-seeds этапа 6 9001–9399 и seed 42 этапов 1–4) |

## Потоки случайности

`RngStreams(seed).child("QHKC")`, далее путь из блока, конфигурации, части, класса и номера серии. Пример:
`E1 / pair_stream/phi_plus/projective / K0_vs_K1 / test / class1 / 17`. Каждая серия получает собственное
дерево потоков: `alice_meas`, `bob_meas`, `bob_basis`, `detector_B`, `alice_choice`. Отдельные потоки:
- `synthetic_leak` — вписывание;
- `permutation` — перемешивания и нули.

Ключи порождаются из SHA-256 и не связаны с этими потоками.

## Как воспроизвести

```bash
git checkout qhkc-binary-key-experiment
pip install -e ".[dev,analysis]"
python -m pytest tests/test_qhkc_model.py tests/test_qhkc_pipeline.py
PYTHONPATH=src python -m holo_quant.qhkc --seed 5101 --out reports                    # ≈ 9.5 мин
PYTHONPATH=src python scripts/qhkc_replicate_controls.py 5102 5103 5104 5105 5106 \
    --out reports/QHKC_exploratory_s5101/replication_controls_s5102-5106.json          # несколько минут
PYTHONPATH=src python scripts/qhkc_null_calibration.py --seed 5107 --series 4000 \
    --out reports/QHKC_exploratory_s5101/null_calibration_s5107.json                   # пара минут
```

## Детерминизм [Р]

Основной прогон seed 5101 выполнен дважды:
1. на коде до добавления проверки `audit_builtins`;
2. на финальном коде.

Результаты сравнены по всем блокам, кроме `L_audit` (там добавилась проверка) и времени выполнения:
**0 различий, побитово идентичны**. Подробности — в отчёте прогона ([reports/QHKC_exploratory_s5101/README.md](../../reports/QHKC_exploratory_s5101/README.md)).

## Окружение

- Python 3, numpy, scipy (как этапы 1–4). Дополнительных зависимостей нет.
- Вычисления в float64 / complex128 (`CDTYPE` ядра). HoloCube — complex64.
- Детерминизм проверен на одной машине. На другой сборке numpy / BLAS вероятности могут отличаться в последних
  битах. Теоретически это может изменить отдельный исход, если равномерное число попадёт ровно на границу
  обратной функции распределения. Агрегаты от этого меняются пренебрежимо.
