# Pairs and triples born in a turned position, on IQM Garnet

[Русский оригинал](../PAIRS.md) · English translation. If the two differ, the Russian text is the reference. · [The earlier triples, not born in a turned position](README.md)

The question: do B1 and B2 stand up along the axis of the turn when A1 and A2 are turned at the same moment? What A gives does not matter. What matters is whether the correlation of B1 and B2 becomes higher than
chance at that moment.

Both experiments were run on 26 December 2026.

## Result

**B1 and B2 do not stand up together.** Across the position of birth B1 = B2 for the pairs in 50.1 ± 0.3 % of cases when A is left alone and in 50.3 ± 0.3 % when it is turned. For the triples 51.1 ± 0.6 % and 52.0 ± 0.3 %, a
difference within the scatter. Success would look like about 90 %.

| | Link proven | p with a link | p without a link | Verdict by the rules |
|---|---|---|---|---|
| Pairs `pary3` | 5 of 5 | **0.0022** | 0.64 | a signal, B alone goes to the angle of A |
| Triples `troiki3` | 3 of 4 | 0.76 | 0.47 | nothing |

**The signal of the pairs is almost certainly crosstalk of the chip.** The verdict by the rules stays as it is; the breakdown below was made after the result:

- Nearly all of the response comes from one B of five, QB12 (the neighbour of A on QB7). For the others it is weak or of the opposite sign. A response of entanglement itself would be there in all pairs.
- QB12 responds in the same way **without a link**: 0.083 ± 0.027 against 0.115 ± 0.024 with it. Here 0 means that B does not notice A, 1 that it stands wherever A is turned to. It looks as if the pulse for A slightly turns the neighbouring qubit.
- The common control did not notice this: it averages all pairs, and the crosstalk of one B was lost in it. This is a weakness of the rules. In the next experiment the control has to be computed for every B separately.

To prove this directly, a repetition on QB7–QB12 with more runs without a link is needed. All records: [reports/QHKC_iqm](../../../reports/QHKC_iqm/README.md).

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

## Triples: every particle has its own position of birth

The second scheme, `--triples`: one A is linked with two B at once, four triples. The order and the moments are the same, with one difference: right after the linking **every particle is turned to a position of its own**. The plan
draws 0° or 90° for A, B1 and B2, never the same for all three. In half of the circuits all angles are exchanged. Everything is written in the plan.

From here on everything is counted from the own position of the particle: A is turned to its position of birth or away from it, B is read along or across its own. Two correlations are tested:

1. **B with its own position of birth.** Does it return there when A is turned.
2. **B1 with B2** of the same triple.

**The memory of birth.** The direction of every B is not only taken from the plan but also measured, in the circuits in which B is read before A is turned. One and the same particle cannot be read both at birth and after the turn,
because reading breaks the link. So the average over many equal births is remembered. The result shows for every B where it pointed at birth, where it points when A is in its own position, and where when A is turned away.

In a triple B1 and B2 are linked with each other as well, so along the position of birth they always agree, whatever is done to A. Across it known theory gives 50 %, and a rise is easier to look for there.

## What counts as a signal

| | B1 = B2 across the position of birth, after A is turned there |
|---|---|
| B do not notice the turn (known theory) | 50 % |
| both B stand at the same end of the axis | about 93 % on this chip |
| both lie along the axis, the end is random but common | also about 93 %, although each B alone gives 50/50 |
| B1 and B2 at opposite ends every time | about 7 %, a signal as well |

If the B lie along the axis but each chooses its end by itself, the correlation stays at chance, 50 %. B1 and B2 cannot tell this case from "nothing happened".

## Rules

Written down before any run.

- A pair or triple counts if the link of all its particles is proven: the number of the link is above 1 by three standard errors.
- Any dependence of B on the angle of A is looked for: B goes to the angle of A, repeats its turn, returns to the remembered position of birth, or changes in some other way; alone and together; at every moment and at all of them. Clumps of neighbouring runs and
  shifts by up to 10 circuits earlier or later are looked for as well.
- All tests give one number p. A signal means p < 0.01. If the particles without a link give a signal too, it is crosstalk of the chip.
- For comparison the angles are reshuffled in the same way as the plan itself did it.

Clumps and shifts assume that IQM returns the runs in order and executes the circuits one after another. This is not confirmed.

## Checks of the program

On artificial records from the model of the chip, one job: 240 circuits of 240 runs.

- **False alarms:** 7 in 617 tests, 1.1 % with a threshold of 1 %.
- **What is found:**

| Artificial effect | Share of runs | Pairs | Triples |
|---|---|---|---|
| B stands up at the angle of A | 2 % | 7 of 26 | 17 of 21 |
| | 3 % | 24 of 26 | 21 of 21 |
| B1 and B2 lie down along the axis together, the end is common and random | 2 % (B1 = B2 more often by about 1 %) | 15 of 26 | 10 of 21 |
| | 4 % (by about 2 %) | 26 of 26 | 21 of 21 |

## How to run it

The key and the installation are described in the [experiment with triples](README.md#how-to-run-it).

```powershell
$env:PYTHONPATH = "src"
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.pairs plan pary3 --shots 220
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.pairs submit pary3
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.pairs fetch pary3
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.pairs analyse pary3
```

For triples it is the same with another name: `plan troiki3 --triples --shots 220`.

IQM takes at most 100 circuits at once, so the experiment goes in three parts of 80 circuits: `submit` is repeated three times and asks for confirmation every time. The experiment, pairs or triples, is 52,800 runs, by estimate 23 s and about 12 credits.

The first trial on 26 December 2026 (240 circuits at once) was refused by the server and gave no data. After that, before any data, only the division into parts and the number of runs were changed, 220 instead of 240. The rules are the same.

## Limits

1. A and B stand next to each other, so ordinary interaction is possible. The particles without a link show it.
2. In 4 µs the particles partly lose the link and the position. Only circuits with the same waiting are compared, so the conclusion is not affected, but the sensitivity is lower.
3. On IBM a similar test with two angles and one moment was more precise: [experiment 5](../../qhkc_ibm/en/PARTIAL.md) found no response. New here are the angles, the moments and another chip.
