# Triples on the IQM Garnet processor

[Русский оригинал](../README.md) · English translation. If the two differ, the Russian text is the reference. · [Pairs and triples born in a turned position](PAIRS.md)

The same question as in [experiment 6 for IBM](../../qhkc_ibm/en/TRIO.md): one A is linked with B1 and B2. Do B1 and B2 begin to agree more or less often than 50 % if A is turned? Here it is tested on a machine
of another manufacturer. The way of comparing and the analysis are shared with the version for IBM.

Status on 26 December 2026: the program is ready and checked on IQM's own model of the chip. A trial has run on the processor, the main experiment has not yet.

## Two kinds of triples

**Equal:** (|000⟩ + |111⟩)/√2. A is turned by 0° or 90°. At any angle A gives 0 and 1 equally often, and its result cannot be set.

**Tilted, 80 to 20:** √0.8·|000⟩ + √0.2·|111⟩. A is turned by 0° or 45°. After the turn A gives 0 in 71 % of cases: we almost set its result ourselves. Ideal particles:

| Result of A after a turn by 45° | How often | B1 = B2 |
|---|---|---|
| 0 | 71 % | 70 % |
| 1 | 29 % | 1 % |
| together | | 50 % |

Ordinary quantum mechanics says that the balance is exact: the more often a result comes, the weaker the link that goes with it. If the balance is broken even slightly, the turn of A can be seen in B1 and B2
without the list of A's results.

For each kind there are triples without a link that get the same pulses. All turns use pulses of the same strength and differ only in their phases.

## Decision rules

Written down before the main experiment. There are four questions: does the turn of A change the share of B1 = B2, for equal and for tilted triples, when A is not read and when it is. p is multiplied by 4, and a
signal means p < 0.01. If the triples without a link give a signal too, it is crosstalk of the chip. A triple counts if the equal kind proves a common link of all three particles.

## A correlation of unknown kind

A link that appears when A is turned is of a random kind each time, "equal" or "different". The share of 50 % does not show it. So three more things are looked for in the order of the single runs, without the results of A:

- **clumps:** are neighbouring runs, and triples at the same moment, alike when A is turned;
- **shift:** do B1 and B2 respond to the turn of A in one of the 10 circuits before or after;
- **accumulation:** does the agreement depend on how many A are turned at once.

The rules were written down before the main experiment: five tests, p is multiplied by 5, a signal means p < 0.01. It is assumed that IQM returns the runs in order and executes the circuits one after another; this is not confirmed.

There were 5 false alarms in 318 tests (at a threshold of 5 % exactly 5 %). With two jobs the program finds clumps of neighbouring runs in 3 % of cases (17 of 17), a common kind of the triples in 15 % of runs (33 of 35), a shift
of 1.5 % (36 of 36), and an accumulation of 1 % for every A (36 of 36).

## How it differs from the version for IBM

- The chip has 20 qubits, so 4 triples fit that do not touch one another. A stands next to both B.
- Every repetition is a separate run. The qubits calm down by themselves between the runs.
- In half of the circuits A is not read, in the other half it is read **at the same moment** as B1 and B2. The circuits go in random order.

## How to run it

Google Colab is not needed, everything works on your own computer.

**1. The token.** Create an access token at [resonance.iqm.tech/profile](https://resonance.iqm.tech/profile#access-tokens) and copy it. The site will not show it a second time.

**2. Store the token.** In a terminal, in the project folder:

```powershell
$env:PYTHONPATH = "src"
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.trio login
```

The program asks for the token. It does not appear on the screen, which is normal: paste it and press Enter. It is stored in your user folder, `.iqm`, not in the project. This costs no credits.
Do not send the token to anyone.

**3. A trial.** It shows how many credits a run costs:

```powershell
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.trio plan trial1 --shots 20
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.trio submit trial1
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.trio fetch trial1
```

The charge can be seen on IQM's site.

**4. The main experiment.** The number of runs is chosen after the trial, so that it fits the credits:

```powershell
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.trio plan perekos1 --jobs 3 --shots 600
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.trio submit perekos1
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.trio fetch perekos1
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.trio analyse perekos1
```

`submit` always asks for confirmation and sends one job. The experiment can be split into several jobs: `plan perekos1 --jobs 3 --shots 600`. If the credits do not suffice for all of them, `close perekos1` ends the
sending. This is possible only before the result is computed, so the number of jobs cannot depend on the result.

The trial `proba1` ran on 26 December 2026: 1920 runs, 0.8 s, 1 credit. The link is confirmed for all 4 triples. It has too few data to answer the main question. There were no tilted triples in the trial yet.

If there is no folder `.venv/iqm`: `python -m venv .venv/iqm`, then `.venv/iqm/Scripts/python -m pip install "iqm-client[qiskit]>=37.1.0" pytest`.

## What it costs

A second of Garnet costs 0.5 credits according to IQM's price list. 30 credits are 60 seconds. The trial took 0.8 s and 1 credit was charged, so short jobs are relatively more expensive.

## Check of the program

- **False alarms:** 12 in 1224 tests without any effect, 1.0 % at a threshold of 1 %.
- **Is the link visible:** in the model of the chip B1 and B2 of the equal triples agree in about 91 % of cases if A gave 0 and in 9 % if it gave 1; for the tilted ones in 66 % and 12 %.
- **Sensitivity**, 4 triples, 2 jobs of 96 circuits and 600 runs. "Size" is how much the turn of A changes the share of B1 = B2 for the tilted triples when A is not read:

| Size | Detected |
|---|---|
| 1.5 % | 60 % (371 of 617) |
| 2.0 % | 93 % (569 of 614) |
| 2.5 % | 99.5 % (612 of 615) |

This is much coarser than on IBM, where the same scheme can be tested to hundredths of a per cent. The experiment is a quick check on another machine.

## Limitations

1. A stands next to B1 and B2, so an ordinary interaction is more likely here than on IBM. The triples without a link reveal such crosstalk.
2. When A is read at the same moment as B, the readout error of B may depend on the result of A. The main question here is therefore the one without a reading of A.
3. One short series, one chip.
