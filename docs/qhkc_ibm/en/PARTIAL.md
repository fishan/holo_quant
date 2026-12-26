# Fifth experiment: partly linked pairs

[Русский оригинал](../PARTIAL.md) · English translation. If the two differ, the Russian text is the reference.

**The question:** the first particles of two pairs, A1 and A2, are rotated at the same moment; the second ones, B1 and B2, are read at the same moment and compared **only with each other**. Does their
agreement change with the rotations?

Status on 26 December 2026: the program is ready and checked on a simulator. This experiment has not run on a processor yet.

## Why a partial link

In a fully linked pair the second particle gives 0 or 1 equally often. B1 and B2 therefore agree in half of the cases whatever is done to A1 and A2: they have no point of reference.
Measuring the offset between the pairs beforehand does not help, because it is random each time the pairs are linked anew.

In a **partly** linked pair the second particle gives 0 more often. This is a point of reference that is known in advance, and the link with the first particle remains. The state of a pair is
√(1 − q)·|00⟩ + √q·|11⟩.

| Share of \|11⟩ (q) | Strength of the link (concurrence) | How often B1 = B2 without any effect, ideal particles |
|---|---|---|
| 0 | none, the control | 100 % |
| 0.10 | 60 % | 82 % |
| 0.25 | 87 % | 62.5 % |

## What is done

1. Up to 14 separate pairs A–B are prepared. The pairs are not linked with each other.
2. At the same moment every A is either rotated by 90° or not. The choice is random and separate for each pair. A is not measured.
3. All B are read at the same moment and compared two by two: 91 couples of pairs.
4. The cases with no A rotated, one rotated and both rotated are counted separately.

The pulses are the same in all cases, only their phases differ. In the last of 40 repetitions A is read as well, which shows that the link is there. These data do not answer the main question.

## Decision rules

Written down before the run.

1. A pair counts if the link is confirmed at both strengths: the sum of two correlations is above 1 by at least two standard errors. Without a link it cannot exceed 1.
2. The effect of one rotation and the joint effect of two are tested, for every couple of pairs and on average.
3. The real order of rotations is compared with a thousand random reshuffles. The largest deviation gives a single p. A signal means p < 0.01.
4. The result is computed once.

| With the link | Without the link | Conclusion |
|---|---|---|
| silent | any | the agreement does not change; the limit is known |
| signal | signal | crosstalk of the chip |
| signal | silent | an unexplained signal, **not yet a discovery**: repeat on other qubits and another machine |

Ordinary quantum mechanics predicts that the agreement will not change.

## Check of the program

The simulator checks only the program. It cannot show anything new in nature, because it calculates with the known formulas.

- **False alarms:** 6 in 1042 tests without any effect, 0.6 % at a threshold of 1 %.
- **Corrected before the run.** The first version scaled the real data by a scatter that did not include them, which made p slightly too small. It also reported crosstalk when there was no scatter
  at all.

Sensitivity at full size, 14 pairs with 380 thousand measurements each. "Size" is how much rarer B gives 0 when its A is rotated:

| Size | Detected |
|---|---|
| 0.2 % | 48 % (38 of 80) |
| 0.3 % | 94 % (75 of 80) |
| 0.4 % | 100 % (40 of 40) |

## Running it

About 6.5 s of processor time are needed.

```powershell
$env:PYTHONPATH = "src"
# simulator
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.partial plan trial5 --device fake_kingston
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.partial simulate trial5 --test answer      # also: none, crosstalk

# processor
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.partial plan chast1 --device ibm_kingston
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.partial submit chast1
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.partial fetch chast1
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.partial analyse chast1
```

## Limitations

1. The experiment is short: it will probably miss an effect weaker than 0.2 %.
2. Both particles are on one chip, so an ordinary interaction cannot be ruled out completely.
3. The control differs in more than the link: its B is almost always 0. Crosstalk that acts only on a one is invisible there.
4. A readout error of B that depends on the state of the unmeasured A could imitate a signal.
5. There is no separate trial, because there is no time for it. If the job takes longer than 8 s, the processor stops it and there will be no result.
