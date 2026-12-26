# Fifth experiment: pairs with a common position of birth

[Русский оригинал](../PARTIAL.md) · English translation. If the two differ, the Russian text is the reference.

**The question:** all pairs are linked with the same rotation. Then the first particles, A1 and A2, are turned at the same moment, either exactly to the position of birth or away from it. The second ones,
B1 and B2, are read at the same moment and compared **only with each other**. Does their agreement change when the A particles hit the position of birth?

**The answer: no.** The experiment `rod1` ran on 26 December 2026 on `ibm_kingston` and took 6 s.

## Result

The partial link is confirmed for all 14 pairs: the sum of two correlations is between 1.31 and 1.69, while without a link it cannot exceed 1. Every B was measured 393,120 times.

How often B1 = B2, %:

| Share of \|11⟩ | at birth | both A miss | one hits | both hit |
|---|---|---|---|---|
| 0 (control) | 93.55 | 93.41 | 93.54 | 93.64 |
| 0.10 | 77.94 | 77.76 | 77.75 | 77.88 |
| 0.25 | 61.05 | 61.05 | 61.04 | 60.98 |

| Question | Linked pairs | Unlinked pairs | Read before the turn |
|---|---|---|---|
| does a hit matter | **no**, p = 0.20 | no, p = 0.28 | no, p = 1 |
| does the turn itself matter | **no**, p = 0.87 | no, p = 1 | no, p = 0.95 |

- A hit of one A changes the agreement by +0.055 ± 0.058 % (q = 0.10) and −0.033 ± 0.043 % (q = 0.25), which cannot be told from zero. An effect stronger than about 0.2 % is excluded.
- B1 and B2 do not agree beyond their common tilt: +0.001 ± 0.007 % and +0.028 ± 0.013 % after the turn, −0.027 ± 0.013 % and −0.009 ± 0.022 % at birth. Two of the four numbers are two standard errors away
  from zero, but their signs differ, and this quantity was not meant for the conclusion.

All data, the circuit, the state of the chip and the journal: [reports/QHKC_ibm/rod1](../../../reports/QHKC_ibm/rod1). Anyone can compute the result again, only numpy is needed:

```bash
python -m holo_quant.qhkc_ibm.journal check reports/QHKC_ibm/rod1
python -m holo_quant.qhkc_ibm.partial again reports/QHKC_ibm/rod1
```

## Why a partial link

A fully linked pair has no position of its own: the second particle gives 0 or 1 equally often, and B1 and B2 agree in half of the cases.
A **partly** linked pair remembers the position in which it was born: along it B gives 0 more often, in every pair alike. This is a point of reference, and the link with A remains.

The state of a pair is √(1 − q)·|00⟩ + √q·|11⟩, turned as a whole by the angle of birth.

| Share of \|11⟩ (q) | Strength of the link (concurrence) | How often B1 = B2 without any effect, ideal particles |
|---|---|---|
| 0 | none, the control | 100 % |
| 0.10 | 60 % | 82 % |
| 0.25 | 87 % | 62.5 % |

## What is done

1. **Birth.** Up to 14 separate pairs A–B are prepared. Right after linking, both particles of every pair are turned by 0° or 90°. The angle is random but common to all pairs. The pairs are not linked
   with each other.
2. **Turn.** At the same moment every A is set to 0° or 90°, chosen separately for each pair. A is not measured.
3. **Reading.** All B are read at the same moment along the position of birth and compared two by two: 91 couples of pairs.
4. **Reading at birth.** In 10 of 40 repetitions B is read **before** A is turned: this is the initial agreement.

| Pairs born | A set to 0° | A set to 90° |
|---|---|---|
| at 0° | hit | miss |
| at 90° | miss | hit |

This separates a hit from the action of the pulse itself. All turns use the same pulses and differ only in their phases.
In the last repetition A is read as well, which shows that the link is there. These data do not answer the main question.

## Decision rules

Written down before the run. The first version, without a position of birth, has never run on a processor.

1. A pair counts if the link is confirmed at both strengths: the sum of two correlations is above 1 by at least two standard errors. Without a link it cannot exceed 1.
2. There are two questions: does a hit matter, and does the turn itself matter, 90° instead of 0°. For each, the effect of one A and the joint effect of two are tested, for every couple of pairs and on
   average.
3. The real order of turns is compared with 2000 random reshuffles. p is multiplied by 2 for the two questions. A signal means p < 0.01.
4. The result is computed once.

| Linked pairs, read after the turn | Controls: unlinked pairs and reading before the turn | Conclusion |
|---|---|---|
| silent | any | the agreement does not change; the limit is known |
| signal | signal | crosstalk of the chip |
| signal from a hit only | silent | an unexplained signal, **not yet a discovery** |
| signal from the turn itself as well | silent | an unexplained signal, but crosstalk is likely |

The difference "after the turn minus at birth" is printed but decides nothing, because the order of these readings is not random.

Ordinary quantum mechanics predicts that the agreement will not change.

## Check of the program

The simulator checks only the program. It cannot show anything new in nature, because it calculates with the known formulas.

- **False alarms:** 2 in 222 tests without any effect, 0.9 % at a threshold of 1 %.
- **Sensitivity** at full size, 14 pairs with 380 thousand measurements each. "Size" is how much rarer B gives 0 when its A hits the position of birth:

| Size | Detected |
|---|---|
| 0.2 % | 52 % (24 of 46) |
| 0.3 % | 94 % (44 of 47) |
| 0.4 % | 100 % (47 of 47) |

## The journal

Everything is kept, so that a finding can be checked, explained and published:

- **every single measurement** of every B, in order, not only averages;
- the exact circuit, all angles and the settings of the job;
- the state of every qubit (frequency, lifetimes, errors) at the time of sending and of running;
- IBM's time marks, versions of the programs, the commit;
- the result with a table of responses.

The records of the journal are chained by checksums, so nothing can be changed afterwards unnoticed. The program sends nothing until the rules have been committed to git.
Job numbers and data of the IBM account stay out of the journal, so it can be published as a whole.

The table of responses holds one separate quantity: the agreement of B1 and B2 **beyond** their common tilt. An equal tilt makes them agree without any link between B1 and B2; a real cross link would show
up here.

## From a signal to a law

One signal is not a law yet. The order is:

1. The controls are silent and the journal is intact.
2. A repetition on other qubits and on another machine, with the same rules, gives the same.
3. The law is fitted to one part of the data and tested by a prediction for another part that has not been measured yet: other angles, strengths of the link, distances.
4. The law enters the simulator as a separate rule that can be switched off, marked as a hypothesis. A signal that the simulator shows after that proves nothing, because we have put it there.
5. The data, the program and the journal are published. If there is no signal, the limit can be published: "the effect is weaker than so many per cent".

## Running it

About 6.5 s of processor time are needed.

```powershell
$env:PYTHONPATH = "src"
# simulator
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.partial plan trial5 --device fake_kingston
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.partial simulate trial5 --test match       # also: none, turn, crosstalk

# processor
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.partial plan rod1 --device ibm_kingston
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.partial submit rod1
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.partial fetch rod1
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.partial analyse rod1

# journal
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.journal check rod1
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.journal export rod1 --out FOLDER
```

## Limitations

1. The experiment is short: it will probably miss an effect weaker than 0.2 %.
2. Both particles are on one chip, so an ordinary interaction cannot be ruled out completely.
3. The turn at birth is made right after the linking pulse, while the particles are still side by side, not strictly at the same time. There are only two positions: 0° and 90°.
4. The unlinked pairs differ in more than the link: their B almost always gives 0. Crosstalk that acts only on a one is invisible there.
5. A readout error of B that depends on the state of the unmeasured A could imitate a signal.
6. There was no separate trial, because there was no time for it.
