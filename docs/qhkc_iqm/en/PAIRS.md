# Separate pairs born in a turned position, on IQM Garnet

[Русский оригинал](../PAIRS.md) · English translation. If the two differ, the Russian text is the reference. · [The experiment with triples](README.md)

The question: do B1 and B2 stand up along the axis of the turn when A1 and A2 are turned at the same moment? What A gives does not matter. What matters is whether the correlation of B1 and B2 becomes higher than
chance at that moment.

Status on 26 December 2026: the program is ready and checked on a model of the chip. Nothing has run on the processor yet.

## Order of the experiment

1. A1–B1, A2–B2 and three more such pairs are linked separately from one another. The pairs do not touch.
2. **Birth in a turned position.** Right after the linking both particles of every pair are turned to one position, 0° or 90°, common to all pairs. So it is known in advance where a B that stands up would point.
3. **All A are turned at the same moment** to 0°, 30°, 60° or 90°.
4. **All B are read at the same moment** along 0° or 90° and compared only with each other.

The link is partial, 87 %. A fully linked pair does not remember its position, and birth in a turned position would change nothing.

| When B is read | What for |
|---|---|
| before A is turned | whether a signal comes earlier |
| right after the turn | the main case |
| A held for 1 µs and 4 µs | whether the action accumulates |
| A and B read together | whether the reading of A matters; it also proves the link |

**The sample.** In a third of the circuits the particles are not linked and get the same pulses. Their B stand in the position of birth for certain: this is the control and also an example of what success would look like.

## What counts as a signal

| | B1 = B2 across the position of birth, after A is turned there |
|---|---|
| B do not notice the turn (known theory) | 50 % |
| both B stand at the same end of the axis | about 93 % on this chip |
| both lie along the axis, the end is random but common | also about 93 %, although each B alone gives 50/50 |

If the B lie along the axis but each chooses its end by itself, the correlation stays at chance, 50 %. B1 and B2 cannot tell this case from "nothing happened".

## Rules

Written down before any run.

- A pair counts if its link is proven: the sum of two correlations is above 1 by three standard errors.
- Any dependence of B on the angle of A is looked for: B goes to the angle of A, repeats its turn, or changes in some other way; alone and together; at every moment and at all of them. Clumps of neighbouring runs and
  shifts by up to 10 circuits earlier or later are looked for as well.
- All tests give one number p. A signal means p < 0.01. If the particles without a link give a signal too, it is crosstalk of the chip.
- For comparison the angles are reshuffled in the same way as the plan itself did it.

Clumps and shifts assume that IQM returns the runs in order and executes the circuits one after another. This is not confirmed.

## Checks of the program

On artificial records, one job: 5 pairs, 240 circuits of 240 runs.

- **False alarms:** 9 in 1046 tests, 0.9 % with a threshold of 1 %.
- **What is found:**

| Artificial effect | Share of runs | Found |
|---|---|---|
| B stands up at the angle of A | 2 % | 18 of 35 |
| | 3 % | 31 of 35 |
| | 5 % | 21 of 21 |
| All B lie down along the axis, the end is common and random | 10 % | 0 of 35 |
| | 15 % (B1 = B2 more often by about 1 %) | 30 of 35 |
| | 20 % (by about 2 %) | 21 of 21 |

## How to run it

The key and the installation are described in the [experiment with triples](README.md#how-to-run-it).

```powershell
$env:PYTHONPATH = "src"
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.pairs plan pary1 --shots 240
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.pairs submit pary1
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.pairs fetch pary1
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.pairs analyse pary1
```

One job is 57,600 runs, by estimate 25 s and 12–13 credits. `submit` always asks for confirmation.

## Limits

1. A and B stand next to each other, so ordinary interaction is possible. The particles without a link show it.
2. In 4 µs the particles partly lose the link and the position. Only circuits with the same waiting are compared, so the conclusion is not affected, but the sensitivity is lower.
3. On IBM a similar test with two angles and one moment was more precise: [experiment 5](../../qhkc_ibm/en/PARTIAL.md) found no response. New here are the angles, the moments and another chip.
