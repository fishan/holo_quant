# Our own experiment on an IBM quantum processor

[Русский оригинал](../EXPERIMENT.md) · English translation. If the two differ, the Russian text is the reference.

**The question:** does the second particle hear what is done to the first if only entanglement connects them?

## Result: the second particle does not hear

Run `opyt1` was carried out on 25 December 2026 on `ibm_kingston`: 12 jobs, 10 pairs, 4.3 million runs per pair. It used 520 s of processor time, including a check of the order of runs.

| Check | Result |
|---|---|
| Entanglement | present in all 10 pairs: S from 2.03 to 2.58, the limit is 2 |
| **Does the second particle hear the transformations of the first** | **no**, p = 0.24 (threshold 0.01); mean shift below 0.10 % |
| The same without entanglement (crosstalk of the chip) | no, p = 0.25; below 0.14 % |
| The same with both particles measured | no, p = 0.19; below 0.17 % |
| **Schumann frequencies** | **no**, p = 0.35 |
| Foreign frequencies | no, p = 0.22 |

![Result](../../../reports/QHKC_ibm/opyt1/result_en.png)

- The pairs really are connected, but an action on one particle did not show at the other. This agrees with quantum mechanics.
- The crosstalk present in the [open data](README.md) from older processors is not seen here. On `ibm_kingston` there was no signal in those data either.
- **Not excluded:** a shift below 0.1 %, a weak or wandering rhythm, other transformations and other frequencies.

All numbers: [report.txt](../../../reports/QHKC_ibm/opyt1/report.txt) (in Russian), [result.json](../../../reports/QHKC_ibm/opyt1/result.json). The records of the runs (8 MB) are kept locally, not in git.

## What happens in the experiment

Ten pairs of qubits 4 steps apart are chosen on the chip. In every run a pair is connected, the first particle is transformed in one of two ways and the second is measured.
The variants are shuffled at random, separately for each pair:

| Variant | Share | Purpose |
|---|---|---|
| **Main:** connected, the first particle is transformed but **not measured** | 50 % | answers the question |
| The same pulses without the connection | 25 % | catches ordinary crosstalk inside the chip |
| Connected, both measured | 17.5 % | confirms entanglement (Bell inequality) |
| Known states 00, 01, 10, 11 | 7.5 % | readout errors |

The first particle is left unmeasured on purpose. In the [open IBM data](README.md) a false signal came from a readout error that depends on its outcome. Here there is no outcome.

## Tuning to the Schumann frequencies

The runs follow each other every 0.11 ms, so a job is a continuous 40 s record of the second particle. The program searches it for a rhythm near 7.83, 14.3, 20.8, 27.3 and 33.8 Hz that
**depends on what is done to the first particle**. This costs no processor time.

- The Schumann resonance is broad and wanders, so a band of ±0.5 Hz around each frequency is searched.
- Foreign frequencies serve for comparison: 11, 17.5, 24, 30.5 and 37 Hz.
- The chip's own hum gives no false alarm, because it does not depend on the actions on the first particle.
- In a noise-free check a steady rhythm of 0.3 % was always found (3 of 3), one of 0.2 % in two cases of three. A wandering rhythm is harder to notice.
- **No mechanism is known by which these frequencies would act on the qubits.** The Schumann resonance is a very weak electromagnetic field and the chip is shielded. This is a test of a hypothesis.
- In this experiment the first particle is transformed in random order, not in a 7.83 Hz rhythm. Only the listener is tuned.

### Correction after the first job

At first the program assumed that circuits run one after another with a step of 0.104 ms. The first job showed a different step, 0.1117 ms. The order was checked by a separate 4 s job without qubit
reset (`python -m holo_quant.qhkc_ibm.order`): the state of a qubit repeats the outcome of the **previous circuit** (correlation 0.62), not of the previous run of the same circuit (0.01).
So the circuits take turns, one run each.

The frequency calculation was rewritten before the main result was opened. By then only entanglement, readout errors, timing and the correlation of neighbouring runs of the first job had been looked at.
The plan, the threshold p < 0.01 and the rules for the main question did not change.

## Search over all frequencies

After the experiment the same records were searched for a response at **any** frequency, not only the five chosen ones. The transformations came in random order, so they contain all rhythms at once.
The rules and the program were saved before the search (`154203b`), but the search is **exploratory**: these data had already answered the main question.

| Searched for | Where | Places checked | Result |
|---|---|---|---|
| a rhythm of the second particle that depends on the actions on the first | 0–4478 Hz, step 0.025 Hz, width up to 1 Hz | 12.9 million | none, p = 1 |
| a delayed repetition of the actions | 0–17.8 ms | 3840 | none, p = 1 |
| response by frequency | 56–4478 Hz, step 56 Hz | 1920 | none, p = 1 |

p is corrected for the number of places checked. The control searches (pairs without entanglement, settings of another job) are silent too. The second particle shows no rhythms of its own, such as mains
hum at 50 or 60 Hz.

**What the search would have found** (artificial records without chip noise, all pairs responding alike): a steady rhythm of ±0.18 % in 6 cases of 6, a delayed repetition of ±0.08 % in 3 of 3.
Without a signal there was 1 false alarm in 207 cases.

**What it does not test:** a rhythm that changes its frequency faster than within a second, and rhythms weaker than these limits. A response delayed by one slot or more would link **different** pairs of
particles, because the qubits are reset after every run: that would be a trace in the chip, not in the entanglement of one pair.

All numbers: [report.txt](../../../reports/QHKC_ibm/opyt1_sweep/report.txt) (in Russian), [result.json](../../../reports/QHKC_ibm/opyt1_sweep/result.json).

## Agreement between the second particles

An idea of the project's owner: look not at one second particle but at the **agreement of two second particles** from different pairs. All pairs were measured at the same time, so the records contain 45
such couples. The rules were saved before the check (`18a65b4`); the check is exploratory.

| Question | Result |
|---|---|
| Does the correlation of the second particles change with the actions on the first | **no**, p = 1; the mean change is no more visible than 0.05 ± 0.03 % |
| Is there any correlation between the second particles at all | no, p = 1; 0.00–0.02 % ± 0.03 % on average |
| The same without entanglement (does the correlation change) | no, p = 0.34 |

For comparison: the correlation of the first and the second particle **inside** a pair, when both are measured, is about 60 %, and turning the first changes it from −61 to +60 %. On artificial records the
method always finds a change of 0.1 %.

Here every pair is connected on its own. These records do not test the case in which all four particles are connected.

All numbers: [report.txt](../../../reports/QHKC_ibm/opyt1_between/report.txt) (in Russian), [result.json](../../../reports/QHKC_ibm/opyt1_between/result.json).

## Decision rules

Written before the run and not changed after it.

1. A pair counts if the Bell inequality is violated by at least three standard errors.
2. A signal counts if p < 0.01 for all pairs together. The threshold for the frequencies is the same, for all five at once.
3. The result is computed once, when all jobs are finished. Jobs that failed on IBM's side are excluded.

| Main variant | Without connection | Conclusion |
|---|---|---|
| silent | any | the second particle does not hear; the limit is known |
| signal | signal | ordinary coupling inside the chip |
| signal | silent, but could have missed a signal of this size | no conclusion, more runs needed |
| signal | silent | unexplained signal |

**An unexplained signal is not yet a discovery.** Qubits on one chip can interact, and this acts differently on an entangled pair. The next step would be a new plan: other qubits, a larger distance,
another machine. Only an experiment with separated particles can rule out ordinary coupling completely.

**What to expect:** quantum mechanics predicts silence. The default plan would almost certainly notice a mean shift of 0.13 % or more.

## Preparation (once)

1. Open [quantum.cloud.ibm.com](https://quantum.cloud.ibm.com) and register.
2. Choose the region **us-east** at the top of the page: the free plan exists only there.
3. Instances → Create instance → **Open Plan**. This gives up to 10 minutes of processor time in 28 days. Do not choose a paid plan.
4. Create an **API key** on the main page and copy it. Never send it to anyone, chats included.
5. If the software is not installed yet, install it into a separate folder:

```powershell
py -3.13 -m venv .venv/ibm
$env:PIP_CONFIG_FILE = "nul"
.venv/ibm/Scripts/python -m pip install qiskit==2.6.3 qiskit-ibm-runtime==0.53.0 qiskit-aer==0.18.4 scipy matplotlib pytest
```

6. In every new PowerShell window, in the project folder:

```powershell
$env:PYTHONPATH = "src"
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm login
```

The program asks for the key and does not show it. Qiskit stores it as plain text in your user folder (`.qiskit/qiskit-ibm.json`); it never enters the project.

## Trying it on a simulator

No registration needed. The program's messages are in Russian.

```powershell
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm plan proba --device fake_kingston
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm simulate proba                  # about 40 seconds
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm simulate proba --test rhythm    # artificial 7.83 Hz rhythm: the program must find it
```

Other artificial signals: `--test channel` and `--test crosstalk`.

## The real experiment

```powershell
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm devices                              # processors and remaining time
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm plan opyt1 --device ibm_kingston     # a processor from the list
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm submit opyt1 --jobs 1                # one job first
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm fetch opyt1                          # collect what is finished
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm analyse opyt1 --partial              # is there entanglement
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm submit opyt1 --jobs 11               # the rest
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm fetch opyt1
.venv/ibm/Scripts/python -m holo_quant.qhkc_ibm analyse opyt1                        # result
```

- The whole plan takes about 480 s of the 600 free seconds.
- After the first job compare the time used with the estimate of 40 s. If it is much larger, do not send the rest.
- `submit` asks for confirmation (type `да`). It refuses if the plan is not free or there is not enough time.
- The plan is sealed with a checksum, and no job is sent twice.

## Limitations

1. Both particles are on one chip, so ordinary interaction between them cannot be ruled out completely.
2. The control without the connection is more sensitive to some disturbances and less to others, because the state of the qubits is different.
3. The order of runs was established in a separate short job and carried over to the whole experiment. The time step comes from IBM's marks for every job.
4. The simulator includes gate and readout errors but not the interaction of neighbouring qubits.

Sources: [IBM plans](https://quantum.cloud.ibm.com/docs/en/guides/plans-overview), [creating an instance](https://quantum.cloud.ibm.com/docs/en/guides/instances),
[API key](https://quantum.cloud.ibm.com/docs/en/guides/save-credentials).
