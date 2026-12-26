# Third experiment: the other Schumann frequencies

[Русский оригинал](../SERIES.md) · English translation. If the two differ, the Russian text is the reference.

**The question:** does the second particle hear the rhythm of the first at 14.3, 20.8, 27.3 or 33.8 Hz?

Status on 26 December 2026: the program is ready and checked on a simulator. This experiment has not run on a processor yet.

The [second experiment](RHYTHM.md) tested 7.83 Hz and found no response. The design here is the same, only the frequency changes:

- Five frequencies: four Schumann frequencies and one **foreign, 24.05 Hz**, half-way between 20.8 and 27.3. It will show whether the Schumann frequencies are special if a signal appears.
- 14 pairs, the same circuit for all frequencies, two jobs per frequency. The first jobs of all frequencies run first, then the second ones, so slow changes of the chip affect all frequencies equally.
- A round now holds several cycles of the rhythm, which removes the former limit of 10 Hz.
- Every slot has 50 repetitions instead of 40. Each pair gets more than 7 million measurements per frequency, twice as many as in the second experiment.

## Decision rules

Written before the run.

1. Every frequency is judged by the [rules of the second experiment](RHYTHM.md#decision-rules).
2. There are four Schumann frequencies, so p of each is multiplied by 4. A signal is p < 0.01 after the multiplication.
3. The result is computed once, when all jobs of all frequencies are finished.

| Where the rhythm is heard | Conclusion |
|---|---|
| nowhere | the second particle does not hear the rhythm; the limit is known for every frequency |
| without entanglement too | coupling inside the chip |
| at a Schumann frequency but not at the foreign one | unexplained signal, **not yet a discovery**: repeat on other qubits and another machine |
| at the foreign one too | the Schumann frequencies are not special; a repeat is needed as well |

## Check of the calculation

Model without chip noise, full size of the experiment.

- **False alarms:** without a signal p < 0.01 comes up in 1 % of cases (6700 runs), as it should.
- **Sensitivity** (20.8 Hz, 60 runs each, corrected for 4 frequencies):

| Difference between half-cycles | Found if the pairs respond alike | Found by the test of single pairs (any signs) |
|---|---|---|
| 0.05 % | 73 % | 13 % |
| 0.07 % | 98 % | 53 % |
| 0.10 % | 100 % | 98 % |

## Running it

About 564 s of 600 are needed and the program asks for another 5 % in reserve, so the allowance must be fully renewed. The first two experiments ran on 25 December, so this happens on **23 January 2027**.
The program checks the remaining time itself and sends nothing without it.

```powershell
$env:PYTHONPATH = "src"
# simulator
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.series plan proba3 --device fake_kingston
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.series simulate proba3 --at 27.3           # artificial response at one frequency

# processor
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.series plan shum1 --device ibm_kingston
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.series trial shum1                         # trial, about 5 s
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.series fetch shum1
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.series submit shum1                        # 10 jobs, about 559 s
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.series fetch shum1
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.series analyse shum1
```

Make the plan on the day of the run: the program chooses the best qubits from fresh data about the chip.

## Limitations

The same as for the second experiment: both particles on one chip, one transformation with two phases, no known mechanism for the Schumann frequencies.
