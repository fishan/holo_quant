# Second experiment: the first particle is transformed at 7.83 Hz

[Русский оригинал](../RHYTHM.md) · English translation. If the two differ, the Russian text is the reference.

**The question:** does the second particle hear the rhythm in which the first is transformed?

In the [first experiment](EXPERIMENT.md) the transformations came in random order and only the listener was tuned to a frequency. Here the transmitter works in the rhythm too.

## Result: the rhythm is not heard

Run `ritm1` was carried out in the night to 26 December 2026 on `ibm_kingston`: 14 pairs, 3.8 million measurements of the second particle per pair. It used 72 s of processor time including the trial.
The rules and the program were saved before the run, commit `847eeb2`.

| Check | Result |
|---|---|
| Frequency of the rhythm by IBM's time marks | 7.827 Hz |
| Order of runs | correct in both jobs |
| Entanglement | present in all 14 pairs: S from 2.32 to 2.56, the limit is 2 |
| **Does the second particle hear the rhythm of the first** | **no**, p = 1 corrected for two tests (threshold 0.01); difference between half-cycles below 0.08 % |
| The same without entanglement, same pulses | no, p = 0.15; below 0.15 % |
| Double frequency (check of the calculation) | silent, as it must be |
| Common hum of the chip at this frequency | not seen |

![Result](../../../reports/QHKC_ibm/ritm1/result_en.png)

- A response with any delay was searched for, in each pair separately and in all together.
- The result agrees with the first experiment and with quantum mechanics.
- **Not excluded:** a difference below 0.08 %, other frequencies and other transformations.

All numbers: [report.txt](../../../reports/QHKC_ibm/ritm1/report.txt) (in Russian), [result.json](../../../reports/QHKC_ibm/ritm1/result.json). The records of the runs are kept locally.

## How the rhythm is made

- One cycle of 7.83 Hz lasts 127.7 ms. It is divided into 300 slots of 0.43 ms.
- For half of the cycle the first particle is transformed in one way, for the other half in the other. Every pair has its own random start of the cycle.
- In every slot the pair is connected, transformed, measured and reset 40 times in a row. In the first experiment this time was spent waiting.
- In 2/3 of the slots the pair is entangled, in 1/3 it is not. The pulses are **the same**, only their phases change, so the control is stricter than before.
- In 39 repetitions of 40 the first particle is not measured, and only these give the main result. The last repetition measures both, which shows the entanglement.
- Watchman qubits show in every job that the slots took turns. Without that there is no rhythm and no conclusion is drawn.

## Decision rules

Written before the run.

1. A pair counts if the Bell inequality is violated by at least three standard errors.
2. We look for a response of the second particle at the frequency of the rhythm **with any delay**. There are two tests: each pair separately and all together. A signal is p < 0.01 corrected for two tests.
3. There can be no signal at double the frequency. If there is one, the calculation is wrong.
4. The result is computed once, when all jobs are finished.

| What is seen | Conclusion |
|---|---|
| nothing | the second particle does not hear the rhythm; the limit is known |
| a rhythm without entanglement too | coupling inside the chip |
| a rhythm common to all pairs, not tied to the start of their cycles | hum of the chip or its surroundings |
| a rhythm only with entanglement, tied to the actions | unexplained signal, **not yet a discovery**: repeat on other qubits and another machine |

## Sensitivity

Checked on a noise-free model, 40 runs for each size. The size is the difference at the second particle between the halves of the cycle.

| Difference | Found if the pairs respond alike | Found by the test of single pairs (any signs) |
|---|---|---|
| 0.07 % | 75 % | 25 % |
| 0.10 % | 100 % | 72 % |
| 0.13 % | 100 % | 100 % |

This is no worse than the first experiment, with about 73 s of processor time instead of 516.

## Running it

The preparation is the same as for the [first experiment](EXPERIMENT.md#preparation-once).

```powershell
$env:PYTHONPATH = "src"
# simulator
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.keyed plan proba2 --device fake_kingston
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.keyed simulate proba2 --test answer        # also: none, late, crosstalk, hum

# processor
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.keyed plan ritm1 --device ibm_kingston
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.keyed trial ritm1                          # trial, about 5 s
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.keyed fetch ritm1                          # order of runs and the true frequency
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.keyed submit ritm1                         # two jobs, about 69 s
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.keyed fetch ritm1
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.keyed analyse ritm1
```

Without a successful trial `submit` sends nothing. The trial is used to adjust the pause so that the rhythm is exactly 7.83 Hz. Another frequency is set with `--hertz`; several frequencies at once are
tested by the [third experiment](SERIES.md).

## Correction of the formula

After the run it turned out that the formula slightly overstated significance: without a signal p < 0.01 came up in 1.7 % of cases instead of 1 %. It ignored the scatter of the noise estimate itself.
This is corrected for new plans. The published numbers of `ritm1` follow the old formula, as written before the run. The corrected one gives the same conclusion: main variant p = 1, below 0.07 %;
without the connection p = 0.32, below 0.14 %.

## Limitations

1. Both particles are on one chip, so ordinary interaction cannot be ruled out completely.
2. One frequency is tested. If a signal appears, the same experiment is needed at a foreign frequency.
3. A "transformation" here is a rotation with one of two phases. Other transformations are not tested.
4. No mechanism is known that would make 7.83 Hz special for qubits. This is a test of a hypothesis.
