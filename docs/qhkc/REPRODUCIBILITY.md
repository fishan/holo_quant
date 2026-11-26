# QHKC: воспроизводимость

## Seeds

| Назначение | Значения |
|---|---|
| exploratory QHKC | 5101–5199 (`experiments.EXPLORATORY_SEEDS`) |
| основной прогон | 5101 |
| повторы контролей | 5102–5106 (`scripts/qhkc_replicate_controls.py`) |
| калибровка нуля | 5107 (`scripts/qhkc_null_calibration.py`) |
| разработка (QUICK, тесты) | 5110–5113, 5198, 5199 |
| KH-v1 (ключевой HoloCube, `configs/qhkc_key_holocube_v1.json`) | 5120–5124; dev-прогон `--quick` 5197; тесты 5199 |
| ключи | `key_seed` 1 (основные), 1001 (ложные); KH-v1: случайные пары ключей 3001–3020 |
| кодовая книга HoloCube | `codebook_seed` 11 (прежний HoloCube на профиле классов) |
| кодовая книга ключевого HoloCube | `codebook_seed` 1 (основной), 2, 3 (развёртка); домен SHA-256 `holo_quant/qhkc/key-holocube/v1`; ключ кубов — `HolographicConfig.key_seed` 7 |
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

KH-v1:

```bash
python -m pytest tests/test_qhkc_key_holocube.py
PYTHONPATH=src python -m holo_quant.qhkc.key_holocube_experiment            # → reports/QHKC_key_holocube_v1/
```

Потоки KH-v1: `RngStreams(seed).child("QHKC-KH-v1")`, далее блок (`N`, `P`, `S`, `K`), конфигурация, класс и
номер серии. Вписывание при каждом ε берётся из своего потока `P / eps<ε> / synthetic_leak`. Исходные серии при
всех ε одни и те же. В `kh_results.json` записаны провенанс (ветка, коммит, грязное ли дерево, версии,
SHA-256 конфигурации, команда) и отпечатки данных каждой оценки.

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
