# Seventh experiment: a map of time

[Русский оригинал](../TIMEMAP.md) · English translation. If the two differ, the Russian text is the reference.

**The questions:** at what moment, how long and how many times must A be turned for B1 and B2 to begin to agree? Can a response come before the turn?

Status on 26 December 2026: the program is ready and checked on a simulator. This experiment has not run on a processor yet.

## Two schemes side by side

| Scheme | Chain of qubits | What is special |
|---|---|---|
| **Pairs** | B1 – A1 – coin – A2 – B2 | A1 is linked only with B1, A2 only with B2. B1 and B2 are independent however they are read. The coin turns A1 and A2 together |
| **Triple** | B1 – · – A – · – B2, the coin next to A | one A is linked with both B. B1 and B2 are independent only when read at 90° |

Both schemes run in one experiment, in the same moments: 8 chains with pairs and 6 triples fit on `ibm_kingston`. B is always read at 90°.

## The quantum coin

So far all turns were written in the plan, and the chip received them in advance. Here a qubit decides, the coin: it is tossed right before the turn, and whether A turns by 90° depends on it. Then the coin is read. Nobody knows
the choice in advance, so a response that comes before the turn cannot be explained by the list of commands.

## What is tested

| Action | Variants |
|---|---|
| **Moment of reading B** | 4 µs before the coin is tossed; together with the turn; right after it; 2, 10 and 40 µs later |
| **Holding** | A is turned, held for 0.2, 2 or 10 µs and turned back; B is read 12 µs after the first turn |
| **Accumulation** | A is swung there and back 1, 4 or 16 times in a row, then B is read |

Every variant is done twice: A is read right after the action, or only after B. In a third of the cases there is no link while the pulses are the same.

**Clumps**, a correlation of unknown kind, are looked for separately: are neighbouring repetitions, chains at the same moment, and B of different chains alike when the turn was made in both places. The results of A are needed only to
prove the link.

## Decision rules

Written down before the run.

1. A chain counts if the link is proved by three standard errors: for pairs the sum of two correlations is above 1 for both, for triples the number |XXX| + (sum of three ZZ)/2 is above 1.5.
2. The first question: does the share of B1 = B2 depend on the coin under at least one condition. There are 96 tests (2 schemes, 24 conditions, every chain and the average), the smallest p is multiplied by 96.
3. The second question: are there clumps. There are three tests, p is multiplied by 3.
4. A signal means p < 0.01. If it is there without a link as well, it is crosstalk of the chip. A signal without crosstalk is not yet a discovery: repeat on other qubits and another machine.

The coin is random in every repetition, so a slow drift of the chip does not distort the result.

## Check of the program

- **False alarms:** 3 in 404 tests without any effect, 0.7 % at a threshold of 1 %.
- **Is the link visible:** in the model of the chip B1 and B2 agree after the turn in 95 % of cases if A1 and A2 gave the same result (for a triple, if A gave 0) and in 5 % otherwise. The same holds when B was read before the coin was
  tossed: the order of events changes nothing. Without the results of A it is 50 %.
- **Sensitivity** at full size, 280 s, for one condition (from the formula for the error, checked on the simulator at a smaller size):

| Shift of the share of B1 = B2 | Pairs | Triples |
|---|---|---|
| 0.25 % | 71 % | 48 % |
| 0.30 % | 92 % | 77 % |
| 0.35 % | 99 % | 93 % |

## Running it

About 280 s are needed, five jobs. The first one serves as a trial. The journal is kept as in [experiment 5](PARTIAL.md).

```powershell
$env:PYTHONPATH = "src"
# simulator
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.timemap plan trial7 --device fake_kingston --seconds 25 --jobs 1
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.timemap simulate trial7 --test before      # also: none, after, hold, swing, clumps, together, crosstalk

# processor
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.timemap plan karta1 --device ibm_kingston
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.timemap submit karta1                      # the first job, 56 s
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.timemap fetch karta1
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.timemap submit karta1 --jobs 4             # the others
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.timemap fetch karta1
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.timemap analyse karta1
```

## Limitations

1. All particles are on one chip. In the pairs A stands next to its B, so an ordinary interaction cannot be ruled out completely.
2. The coin turns A1 and A2 one after the other, a fraction of a microsecond apart.
3. The time of holding is limited by the life of the link. Up to 10 µs are tested, and readings up to 40 µs after the turn.
4. The speed of the pulse itself is not varied.
5. The simulator does not include the losses during the wait.
