# Triples on the IQM Garnet processor

[Русский оригинал](../README.md) · English translation. If the two differ, the Russian text is the reference.

The same question as in [experiment 6 for IBM](../../qhkc_ibm/en/TRIO.md): one A is linked with B1 and B2. Do B1 and B2 begin to agree more or less often than 50 % if A is turned? Here it is tested on a machine
of another manufacturer. The decision rules and the analysis are shared with the version for IBM.

Status on 26 December 2026: the program is ready and checked on IQM's own model of the chip. A trial has run on the processor, the main experiment has not yet.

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
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.trio plan troika1 --shots 1500
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.trio submit troika1
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.trio fetch troika1
.venv/iqm/Scripts/python -m holo_quant.qhkc_iqm.trio analyse troika1
```

`submit` always asks for confirmation and sends one job. The experiment can be split into several jobs: `plan troika1 --jobs 3 --shots 600`. If the credits do not suffice for all of them, `close troika1` ends the
sending. This is possible only before the result is computed, so the number of jobs cannot depend on the result.

The trial `proba1` ran on 26 December 2026: 1920 runs, 0.8 s, 1 credit. The link is confirmed for all 4 triples. It has too few data to answer the main question.

If there is no folder `.venv/iqm`: `python -m venv .venv/iqm`, then `.venv/iqm/Scripts/python -m pip install "iqm-client[qiskit]>=37.1.0" pytest`.

## What it costs

A second of Garnet costs 0.5 credits according to IQM's price list. 30 credits are 60 seconds. The trial took 0.8 s and 1 credit was charged, so short jobs are relatively more expensive.

## Check of the program

- **False alarms:** 4 in 500 tests without any effect, 0.8 % at a threshold of 1 %.
- **Is the link visible:** in the model of the chip B1 and B2 agree in about 90 % of cases if A gave 0 and in 9 % if it gave 1.
- **Sensitivity**, 4 triples, 96 circuits of 1500 runs. "Size" is how much the turn of an unread A changes the share of B1 = B2:

| Size | Detected |
|---|---|
| 1.0 % | 55 % (82 of 150) |
| 1.3 % | 88 % (132 of 150) |
| 1.5 % | 94 % (141 of 150) |

This is about 20 times coarser than on IBM, because there are far fewer data. The experiment is a quick check on another machine, not a replacement for the one on IBM.

## Limitations

1. A stands next to B1 and B2, so an ordinary interaction is more likely here than on IBM. The triples without a link reveal such crosstalk.
2. When A is read at the same moment as B, the readout error of B may depend on the result of A. The main question here is therefore the one without a reading of A.
3. One short series, one chip.
