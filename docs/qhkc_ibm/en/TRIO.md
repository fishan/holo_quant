# Sixth experiment: one A and two B

[Русский оригинал](../TRIO.md) · English translation. If the two differ, the Russian text is the reference.

**The question:** one particle A is linked with two others at once, B1 and B2. While A is left alone, B1 and B2 are independent of each other. Do they begin to agree if A is turned or read?

Status on 26 December 2026: the program is ready and checked on a simulator. This experiment has not run on a processor yet.

## What happens in a triple

The state of the triple (called GHZ) is (|000⟩ + |111⟩)/√2. A is in the middle.

- **Read straight**, all three results are random but equal.
- **Read at 90°**, B1 and B2 agree in 50 % of cases, so they are independent. This is the starting condition of the experiment.

If A is turned by 90° and read, a full link between B1 and B2 appears every time. But its kind is random:

| A turned by 90° and read | B1 and B2 at 90° (ideal particles) |
|---|---|
| A gave 0 | always agree |
| A gave 1 | always disagree |
| the result of A is not known | 50 % |

If A is read without the turn, no such link at 90° appears. So the action on A really creates the link, and sorting by the results of A shows it. Ordinary quantum mechanics says that **without sorting**
exactly 50 % remain. This is what the experiment tests.

## What is done

1. Up to 14 separate triples B1–A–B2 are prepared.
2. Every A is turned by 0° or 90°. The choice is random and separate for each triple.
3. In half of the repetitions A is then read and set to 0. In the other half it is not read, and both B wait just as long.
4. Then B1 and B2 are read at the same moment and compared with each other.

In a third of the cases the triple is not linked while the pulses are the same: this is the control. There B1 and B2 are independent as well.

## Decision rules

Written down before the run.

1. A triple counts if a common link of all three particles is proved: the number |XXX| + (sum of three ZZ)/2 is above 1.5 by at least three standard errors. If only two of the three are linked, it cannot
   exceed 1.5.
2. There are two questions: does the turn of A change the share of B1 = B2 when A is not read, and when it is. For each, every triple and the average of all triples are tested.
3. The real order of turns is compared with 5000 random reshuffles. p is multiplied by 2 for the two questions. A signal means p < 0.01.
4. The result is computed once, when all jobs are ready.

| Linked triples | Unlinked triples | Conclusion |
|---|---|---|
| silent | any | the action on A cannot be seen in B1 and B2; the limit is known |
| signal | signal | crosstalk of the chip |
| signal from the turn alone | silent | an unexplained signal, **not yet a discovery** |
| signal only if A was read | silent | an unexplained signal; readout errors have to be checked first |

The difference "A read minus not read" is printed but decides nothing, because the order of these repetitions is not random.

## Check of the program

The simulator checks only the program, not nature.

- **False alarms:** 6 in 767 tests without any effect, 0.8 % at a threshold of 1 %.
- **Is the link visible:** with the errors of the chip B1 and B2 agree in 96.5 % of cases if A gave 0 and in 3.5 % if it gave 1. Without sorting, 50 %.
- **Sensitivity** at full size, 14 triples, 150 s. "Size" is how much the turn of A changes the share of B1 = B2:

| Size | Detected |
|---|---|
| 0.05 % | 58 % (74 of 127) |
| 0.07 % | 94 % (121 of 129) |
| 0.10 % | 100 % (128 of 128) |

## Running it

About 150 s of processor time are needed, three jobs. The first one serves as a trial: `submit` sends only one by default. The journal is kept as in [experiment 5](PARTIAL.md).

```powershell
$env:PYTHONPATH = "src"
# simulator
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.trio plan trial6 --device fake_kingston
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.trio simulate trial6 --test turn           # also: none, read, crosstalk

# processor
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.trio plan troika1 --device ibm_kingston
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.trio submit troika1                        # the first job, 50 s
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.trio fetch troika1
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.trio submit troika1 --jobs 2               # the others
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.trio fetch troika1
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.trio analyse troika1
```

## Limitations

1. All three particles are on one chip, A two steps away from each B. An ordinary interaction cannot be ruled out completely.
2. After the reading A is set to 0 by a pulse that depends on its result. Its trace on B could imitate a signal.
3. An unmeasured A stays linked with both B while they are read. A readout error that depends on the state of A could imitate a signal as well.
4. Two positions of A are tested, 0° and 90°, and B is read at 90°.
5. The simulator does not include the losses during the wait of about 4 µs.
