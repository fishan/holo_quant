# QHKC-sim S6 — экспорт и анализ Vectron (исследовательский прогон)

Конфигурация `configs/qhkc_sim_s6.json` (sha256 `88a3f67b08e3a69c…`), коммит `5c10550`, время 9 с.

## Предсказания

| ID | Итог | Значения |
|---|---|---|
| V1 | подтверждено | packages = 21; roundtrip_ok = True; bob_only_reads = True |
| V2 | подтверждено | identical = True |
| V3 | подтверждено | local_auc = [0.51986, 0.496618, 0.496791]; local_min_holm_p = 0.372200258557395; positive_auc = [0.107616] |
| V4 | подтверждено | max_abs_auc_difference = 0.006500000000000006 |

## AUC по условиям (5 seeds, 2000 серий)

| условие | AUC Vectron | AUC MF | корреляция оценок | TOST ±0.05 (Vectron) |
|---|---|---|---|---|
| phi_plus__measure_z_vs_measure_x | 0.5199 | 0.5188 | 0.9767 | да |
| partial__pulse_pi2_y_cosine_vs_idle | 0.4966 | 0.4914 | 0.9747 | да |
| partial__local_mode_coupling_vs_idle | 0.4968 | 0.4980 | 0.9741 | да |
| partial__pulse_pi_x_square_vs_idle__coupling_xy | 0.1076 | 0.1011 | 0.9854 | нет |
