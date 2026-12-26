# Fourth experiment: strong actions and time to respond

[Русский оригинал](../RESPONSE.md) · English translation. If the two differ, the Russian text is the reference.

**The questions:**

1. Does the second particle follow a state that is **forced** upon the first?
2. Does it feel **which** measurement was made on the first?
3. Does it feel that the first was measured **at all**?

Status on 26 December 2026: the program is ready and checked on a simulator. This experiment has not run on a processor yet.

In the earlier experiments the first particle was rotated and the second was read immediately. Here the actions are stronger and the second particle has time to change.

## What is done

In every repetition a pair is connected, **one of four actions** is done to the first particle, the second waits 1, 15 or 45 µs and is then read along one of three directions: x, y or z.

| Action | What happens to the first particle |
|---|---|
| leave alone | stays unmeasured until the second has been read |
| set to 0 | measured along z and forced into 0 |
| set to 1 | measured along z and forced into 1 |
| tilted | measured along the tilted axis (1, 1, 1) and set to 0 |

The action, the direction and the presence of the connection are random for every pair and repetition. In one third of the repetitions the pair is not entangled while the pulses are the same, which reveals
crosstalk.

## Why wait, and why a tilted axis

Ordinary quantum mechanics answers "no" to all three questions, and time changes nothing. But if it is slightly **nonlinear**, some versions of the theory allow Gisin's "EPR telephone":

- measuring the first particle puts the second into one of two opposite states, and the set of these states depends on the chosen axis;
- on average the two sets cannot be told apart, so nothing can be seen immediately after the measurement;
- with nonlinearity every state then changes **in its own way**, and in time the averages stop being equal.

For the axes z and x such an effect cancels, so a tilted axis is needed. Two flips of the second particle during the wait remove slow drifts of its frequency and keep the effect we look for. The tests check
this on an artificial law: we put it in ourselves, and it only tests the scheme.

Nonlinearity has been searched for by other means and [not found](https://arxiv.org/abs/2204.11875). What to expect: silence.

## Decision rules

Written before the run.

1. A pair counts if it is entangled: the sum of two correlations exceeds 1 by at least three standard errors. Without entanglement it cannot exceed 1.
2. Every question is answered by two tests: each pair separately and the mean of all pairs. p is multiplied by 2 for the two tests and by 3 for the three questions. A signal is p < 0.01.
3. The result is computed once, when all jobs are finished.

| Connected | Not connected | Conclusion |
|---|---|---|
| silent | any | no; the limit is known |
| signal | signal | crosstalk of the chip |
| signal | silent, but the difference between them is not proved | no conclusion, more data needed |
| signal | silent, difference proved | unexplained signal, **not yet a discovery**: repeat on other qubits and another machine |

**The weak point of the third question.** An untouched first particle stays correlated with the second while the second is read. A readout error that depends on the neighbour could imitate a signal. The first
experiment shows no such error (a difference of about 0.1 % or less), but a signal in this question would need a separate check.

## Sensitivity

Model without decay during the wait, full size of the experiment: 14 pairs, about 7 million repetitions per pair, 20 runs each.

| Effect | Size | Found |
|---|---|---|
| the second particle follows the forced state | 0.2 % | 100 % |
| the tilted axis acts, the effect grows during 45 µs | up to 0.3 % | 90 % |
| the same | up to 0.45 % | 100 % |

Without an effect there were no false alarms in 120 runs. To be told from crosstalk with confidence, a signal must be about 0.6 %.

## Running it

About 284 s are needed, half of the monthly allowance. The allowance is fully renewed on 23 January 2027.

```powershell
$env:PYTHONPATH = "src"
# simulator
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.response plan proba4 --device fake_kingston
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.response simulate proba4 --test force      # also: none, basis, crosstalk

# processor
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.response plan otklik1 --device ibm_kingston
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.response trial otklik1                      # trial, about 4 s
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.response fetch otklik1
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.response submit otklik1                     # 4 jobs, about 280 s
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.response fetch otklik1
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm.response analyse otklik1
```

The second half of the allowance has room for a shortened [third experiment](SERIES.md): `series plan shum1 --device ibm_kingston --seconds 280`. Its limits become about 1.4 times weaker.

## Limitations

1. Both particles are on one chip, so ordinary interaction cannot be ruled out completely.
2. Entanglement is partly lost within 45 µs. It is checked at the shortest wait.
3. One tilted axis and waits up to 45 µs are tested. A slower effect is not excluded.
