# Записи опытов на IQM Garnet / Records of the experiments on IQM Garnet

`pary3` — пять отдельных пар, `troiki3` — четыре тройки, 26.12.2026. Все одиночные чтения, схемы, состояние чипа и журнал. Описание и итог: [русский](../../docs/qhkc_iqm/PAIRS.md), [English](../../docs/qhkc_iqm/en/PAIRS.md).

`pary3`: five separate pairs, `troiki3`: four triples, 26 December 2026. All single readings, circuits, the state of the chip and the journal.

`result.txt` в `pary3` говорит «необъяснённый сигнал»: это вывод по правилам, записанным заранее, и он не исправлен. Объяснение, найденное после итога, — помеха чипа, см. описание.
`result.txt` of `pary3` says "unexplained signal": this is the verdict by the rules written beforehand and it has not been changed. The explanation found after the result is crosstalk of the chip, see the description.

```powershell
$env:PYTHONPATH = "src"
python -m holo_quant.qhkc_iqm.pairs again reports/QHKC_iqm/pary3
python -m holo_quant.qhkc_iqm.pairs each reports/QHKC_iqm/pary3
```
