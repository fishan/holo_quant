# Опубликованные экспериментальные данные для QHKC-sim v3

Используются в `src/holo_quant/qhkc_v3/stage_c_exp.py`. Контрольные суммы SHA-256 всех читаемых файлов записаны
в `configs/qhkc_sim_v3_stage_c_exp.json`; при несовпадении программа останавливается. Файлы получены 2026-12-25.

## delft/ — опыты Белла (в репозиторий не включены)

Исходные записи принадлежат авторам и распространяются на условиях 4TU General Terms of Use, поэтому здесь
только ссылки. Скачать, распаковать и положить `*.txt` в `delft/`:

| Файл | Источник | MD5 архива data.zip |
|---|---|---|
| `bell_open_data.txt` | DOI 10.4121/uuid:6e19e9b2-4a2d-40b5-8dd3-a660bf3c0a31, https://data.4tu.nl/datasets/e8cf2991-3153-48ad-b67d-dfd7d7d97fd3 | 342f29f8288c46575818acd2acebd535 |
| `bell_open_data_2_old_detector.txt`, `bell_open_data_2_new_detector.txt` | DOI 10.4121/uuid:53644d31-d862-4f9f-9ad2-0b571874b829, https://data.4tu.nl/datasets/86781ed5-3d14-4ac1-89a9-5e5cddecd748 | de565fc8e550cdd6684b4182d4235d1f |

Публикации: B. Hensen et al., Nature 526, 682 (2015), arXiv:1508.05949; Sci. Rep. 6, 30289 (2016), arXiv:1603.05705.

## nmn_tomo/ — многовременная томография процесса

C. Giarmatzi et al., «Multi-time quantum process tomography on a superconducting qubit», arXiv:2308.00750.
Файлы без изменений из https://github.com/Christina-Giar/NMN-tomo (дерево 154235f8bbf5e70eb71c325370a67b1894490452),
лицензия MIT — `nmn_tomo/LICENSE`. Счётчики исходов: `NMN_lab_rslts.json` (процессор uq), `NMN_tomog_rerun.json`
(ibm_perth); матрицы и метрики авторов: `Wexp_all.mat`, `Wphys_all.mat`, `rels.npy`, `negs.npy`.

## ucsb/ — томография двух связанных фазовых кубитов

M. Steffen et al., Science 313, 1423 (2006), DOI 10.1126/science.1130886. `tomography.json` — числа, перенесённые из
https://web.physics.ucsb.edu/~martinisgroup/papers/Tomography.txt (девять настроек и две опубликованные матрицы).

## ibm_nosignal/ — измерения на процессорах IBM (в репозиторий не включены)

Опубликованные счётчики исходов, CC BY 4.0, 24 МБ. Скачать с проверкой MD5: `PYTHONPATH=src python -m holo_quant.qhkc_ibm.fetch`.

- [10.5281/zenodo.13771265](https://doi.org/10.5281/zenodo.13771265) — Rybotycki, Białecki, Batle, Bednorz, «Violation of no-signaling on a public quantum computer»
  ([arXiv:2409.11348](https://arxiv.org/abs/2409.11348)): ibm_kyoto, ibm_brisbane, ibm_sherbrooke, ibm_kyiv, 2024.
- [10.5281/zenodo.15633320](https://doi.org/10.5281/zenodo.15633320) — Bednorz, Batle, Białecki, Korbicz, «Closing objectivity loophole in Bell tests on a public quantum
  computer» ([arXiv:2506.08940](https://arxiv.org/abs/2506.08940)): ibm_brisbane, ibm_sherbrooke, ibm_torino, ibm_kingston, IonQ Forte, 2025.

Скрипты авторов из архива не запускались. Анализ: [docs/qhkc_ibm](../../docs/qhkc_ibm/README.md).
