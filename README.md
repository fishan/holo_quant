# holo_quant

**English** · [Русский](README.ru.md)

A research project built around one question:

> Can Alice's action become visible to Bob through an entangled quantum system alone, with no classical channel and no additional physical interaction?

**The answer so far: no.** We looked for such a signal in simulations, in published laboratory data and in our own experiments on a real IBM quantum processor.
Wherever a signal appeared, it came from ordinary physical coupling, from a readout error, or from a channel written into the model by hand.

This is what standard quantum mechanics predicts. The project is not trying to prove a belief. It is meant to either find such a channel or show, with numbers, how weak it would have to be.

## Contents

- [Where things stand](#where-things-stand)
- [Experiments on a real quantum computer](#experiments-on-a-real-quantum-computer)
- [Simulations and published data](#simulations-and-published-data)
- [Goals](#goals)
- [Where to dig next](#where-to-dig-next)
- [How to read the results](#how-to-read-the-results)
- [Project layout](#project-layout)
- [Installation and usage](#installation-and-usage)
- [Research rules](#research-rules)
- [Limitations](#limitations)

## Where things stand

| Work | Status | Result |
|---|---|---|
| Stages 1–4: preregistered experiment on a simulator | done, frozen | no signal; the method does detect an artificial leak of 0.5 % |
| QHKC-sim v2 and its audit | done | no signal; a misleading claim was found and corrected |
| QHKC-sim v3: independent check of the physics | stages A–E done, F not started | no signal; 4 of 9 predictions about published experiments failed |
| Tuner: a receiver for an unknown signature | done on a simulator | finds a tone 36 times weaker than the noise |
| Re-analysis of open IBM data | done | signals explained by crosstalk and readout errors |
| **Own experiment 1 on `ibm_kingston`** | done, 25 Dec 2026 | 10 entangled pairs, **no signal** |
| **Own experiment 2: Alice acts at 7.83 Hz** | done, 26 Dec 2026 | 14 entangled pairs, **no response** |
| Search over all frequencies in the records of experiment 1 | done, exploratory | 0–4478 Hz, **nothing found** |
| Own experiment 3: the other Schumann frequencies | ready, planned for 23 Jan 2027 | — |
| Own experiment 4: forced states and time for Bob to respond | ready, planned for 23 Jan 2027 | — |
| **Own experiment 5: pairs with a common position of birth, only B1 and B2 are compared** | done, 26 Dec 2026 | 14 linked pairs, **the agreement does not change** |
| Own experiment 6: one A linked with two B, B1 and B2 are compared | ready, needs 150 s | — |
| Own experiment 7: [map of time](docs/qhkc_ibm/en/TIMEMAP.md), when, how long and how many times to turn A | ready, needs 280 s | — |
| [Pairs and triples born in a turned position on IQM Garnet](docs/qhkc_iqm/en/PAIRS.md), a machine of another manufacturer: angles and moments of the turn | done, 26 Dec 2026 | B1 and B2 **do not stand up together**; one B of the pairs responds, also without a link: crosstalk |
| [Earlier triples on IQM Garnet](docs/qhkc_iqm/en/README.md) | trial done, replaced by the triples above | — |
| "Picture in a dream" experiment with people | protocol and program ready | no data yet |

## Experiments on a real quantum computer

Three experiments ran on `ibm_kingston`, a 156-qubit superconducting processor, and used 10 minutes of processor time on IBM's free plan.

The idea is the same each time. Two qubits four steps apart on the chip are entangled. The first one is transformed and **not measured**. The second one is listened to.
The first qubit is left unmeasured on purpose: in published data, a readout error that depends on its outcome imitated a signal.

Controls running in the same jobs:

- the same pulses without entanglement, which reveals ordinary crosstalk inside the chip;
- both qubits measured, which proves through the Bell inequality that the pair really is entangled.

| | Experiment 1 | Experiment 2 |
|---|---|---|
| What is done to the first qubit | one of two transformations in random order | the same two transformations alternate at 7.83 Hz |
| Entangled pairs | 10 of 10, S from 2.03 to 2.58 | 14 of 14, S from 2.32 to 2.56 |
| Data per pair | 2.15 million main runs of 4.3 million | 3.8 million main measurements |
| **Does the second qubit respond?** | **no**, p = 0.24 | **no**, p = 1 |
| Upper limit (95 %) | shift below 0.10 % | difference between half-cycles below 0.08 % |
| Schumann resonance frequencies | a rhythm at 7.83, 14.3, 20.8, 27.3 and 33.8 Hz was searched for in the second qubit: none, p = 0.35 | — |

S above 2 means the pair is entangled. A signal would have been declared at p < 0.01, a rule fixed before the runs.

![Response of the second qubit along the cycle](reports/QHKC_ibm/ritm1/result_en.png)

**All frequencies at once.** The random order of experiment 1 contains every rhythm at the same time, so its records were also searched for a response at any frequency from 0 to 4478 Hz and with any
delay up to 17.8 ms: 12.9 million places, **no candidate**. The search was exploratory; it finds an artificial steady rhythm of ±0.18 %.

**Two second particles.** The agreement between the second particles of different pairs was checked as well, 45 couples: it does not depend on what is done to the first particles.

**A common position of birth (experiment 5).** All pairs were linked partly and with the same rotation. Then A1 and A2 were set at the same moment to that position or away from it, and B1 and B2 were compared
only with each other. Their agreement does not depend on it (p = 0.20, an effect stronger than about 0.2 % is excluded). [All data and the journal](reports/QHKC_ibm/rod1) are published.

**What this means.** The connection between the particles is real, but it shows only when the records of both sides are brought together. The record of the second particle alone carries no trace of
what was done to the first.

Details: [experiment 1](docs/qhkc_ibm/en/EXPERIMENT.md) · [experiment 2](docs/qhkc_ibm/en/RHYTHM.md) · [experiment 3, prepared](docs/qhkc_ibm/en/SERIES.md) · [experiment 4, prepared](docs/qhkc_ibm/en/RESPONSE.md) · [experiment 5](docs/qhkc_ibm/en/PARTIAL.md) · [experiment 6, prepared](docs/qhkc_ibm/en/TRIO.md) · [all numbers](reports/QHKC_ibm)

### What the open IBM data showed

Before our own runs we re-analysed published measurements from IBM processors, up to 30 million runs per setting. [Full analysis](docs/qhkc_ibm/en/README.md)

- **There is a signal, but it does not need entanglement.** It is just as strong without it. It is strong when the qubit frequencies match and fades with distance on the chip.
- **A weak signal that appears only with entanglement** is fully described by a readout error that depends on the neighbour's outcome.
- **On `ibm_kingston`** there was entanglement and no signal, which our own experiments confirmed.

## Simulations and published data

### Stages 1–4: a preregistered experiment

Entangled pairs, Alice's actions, Bob's measurements and noise are simulated. Bob's data are encoded into vectors of length 16384 and analysed by two independent holographic cubes, HoloCube
(HRR + FFT + phase), and by classical methods. The cube receives only what Bob could really have. Run `E_decoding_s20261125_30e20845`:

- **No signal:** in all 11 comparisons the discrimination quality is equivalent to chance, |AUC − 0.5| < 0.05.
- **The method is sensitive:** the same pipeline finds an artificial leak of 0.5 % per pair.
- **The cubes do not beat classical methods:** they come close to the classical optimum (efficiency 0.97) and do not exceed it.

[Stage 4 report](reports/E_decoding_s20261125_30e20845/decoding_report.md) · [architecture](docs/ARCHITECTURE.md)

### QHKC-sim v2 and its audit

An extended simulator: open systems, environment with memory, measurements at many times, alternative theories. The audit found a mistake in how results were presented: the Toner–Bacon model,
in which Alice **sends Bob an ordinary bit**, had been described as a source of signalling through entanglement. This was corrected, and the result is negative.

[Current report after the audit](reports/QHKC_sim_audit/FINAL_REPORT.md) · [analysis of the mistakes](docs/qhkc_sim/AUDIT.md)

### QHKC-sim v3: an independent check of the physics

| Stage | What was checked | Predictions fulfilled | Document |
|---|---|---|---|
| A | plan | — | [plan](docs/qhkc_sim_v3/PHYSICS_VALIDATION_PLAN.md) |
| B | three independent engines, 74 scenarios | 7 of 7 | [independent implementation](docs/qhkc_sim_v3/INDEPENDENT_IMPLEMENTATION.md) |
| C | states, channels, measurements, convergence | 16 of 17 | [numerical validation](docs/qhkc_sim_v3/NUMERICAL_VALIDATION.md) |
| C | open systems | 8 of 8 | [open systems](docs/qhkc_sim_v3/OPEN_SYSTEMS_REPORT.md) |
| C | series of Bob's measurements over time | 7 of 7 | [multi-time dynamics](docs/qhkc_sim_v3/MULTI_TIME_DYNAMICS.md) |
| C | comparison with published experiments | **5 of 9** | [experiments](docs/qhkc_sim_v3/EXPERIMENTAL_VALIDATION.md) |
| D | de Broglie–Bohm model, review of alternative theories | 8 of 8 | [audit of models](docs/qhkc_sim_v3/PHYSICS_MODEL_AUDIT.md) |
| E | AxisManifold neural layer against standard methods | 8 of 8 | [Vectron analysis](docs/qhkc_sim_v3/VECTRON_ANALYSIS.md) |
| F | final report | not started | — |

- **The Delft Bell experiment** agrees with our calculation without fitting. The result on one side shows no dependence on the setting of the other (limit about 2–4 %).
- **Numerical errors can fake a signal:** solvers with coarse accuracy create a "transmission" from Alice to Bob that does not exist in the physics.
- **De Broglie–Bohm:** in equilibrium it matches quantum mechanics and gives no signal. Out of equilibrium a signal appears, but this is a known property of the theory, not a finding.
- **AxisManifold** finds weak correlations invisible to linear methods, but it did not beat the best standard method on any task.

[Tables and numbers](reports/QHKC_sim_v3/README.md)

### Tuner: a receiver for a stream with an unknown signature

If some carrier exists, the receiver first has to find its "frequency". The tuner searches for a signature in the open half of a record and tests itself on the sealed half.

- **It finds** a steady tone 36 times weaker than the noise in 80 % of sessions.
- **It stays silent** when there is no stream, including on records of an entangled pair with no physical coupling.

We put the stream into the simulator ourselves, so this is a test of the receiver, not a discovery. [Description and results](docs/qhkc_stream/README.md)

## Goals

1. **Find the channel or bound it.** Every experiment ends with a finding that must be repeated elsewhere, or with a number: a signal, if any, is weaker than this.
2. **Build a receiver that can tune itself** to an unknown transmitter and does not mistake noise, crosstalk or its own errors for a signal.
3. **Test where the known theory could actually fail**, instead of repeating what it forbids most firmly.
4. **Keep everything reproducible**, including failed predictions and our own mistakes.

## Where to dig next

These are ideas, not results. The most promising come first.

1. **Give Bob time.** In the experiments done so far the second qubit was read immediately. If quantum mechanics is slightly nonlinear, a signal through entanglement becomes possible in some versions of
   the theory, but only if Bob's particle **evolves after Alice's action** (Gisin's "EPR telephone",
   [discussion](https://arxiv.org/abs/quant-ph/0012041)). Laboratory searches for such nonlinearity [have found none](https://arxiv.org/abs/2204.11875). The test on our side is
   [prepared](docs/qhkc_ibm/en/RESPONSE.md): a pause of up to 45 microseconds, then a readout.
2. **Measured or not measured.** So far the first qubit has received one of two similar transformations. A stronger contrast is to measure it, leave it alone or force it into a chosen state
   (the prepared experiment 4 does this),
   or to erase and keep the "which path" information. [Quantum erasers have already run on IBM processors](https://arxiv.org/abs/2409.08053). Theory expects interference only after sorting by the partner's result; we would look for it without sorting.
3. **One transmitter, many receivers.** Entangle not two qubits but a group and listen to all the others at once. The sum of many weak responses is easier to notice.
4. **Another machine and other distances.** Repeat on `ibm_fez`. A property of one chip would not repeat there.
5. **More data.** IBM offers active free users 180 more minutes, 18 times the monthly allowance. That would lower the limits about fourfold.

There is also a direction where entanglement is known to work: teleportation, superdense coding and quantum keys. All of them need an ordinary channel or the transfer of a particle.
They do not answer the main question, but they are a working use of the same tools.

## How to read the results

Every scenario belongs to one of three categories:

| Category | What connects A and B | What a signal at Bob's side means |
|---|---|---|
| **1** | entanglement only | would be a discovery; **not found** |
| **2** | physical interaction | ordinary physics, a control |
| **3** | a channel or nonlocal law set by the model | a control: the model shows what was put into it |

Common misunderstandings:

- **Violating the Bell inequality is not signalling.** The correlations are visible only when the records of both sides are brought together.
- **The joint state changes, Bob's state does not.** To see the change, Bob needs Alice's result.
- **A simulator cannot discover unknown physics.** It contains only the laws written into it. That is why the real processor matters.

## Project layout

| Folder | Contents |
|---|---|
| `src/holo_quant/` | core of stages 1–4: simulator, encoding, holographic cubes, decoding, the `holo-quant` command |
| `src/holo_quant/qhkc_sim/` | physics simulator v2–v3 |
| `src/holo_quant/qhkc_ref/` | independent engines for cross-checks |
| `src/holo_quant/qhkc_v3/` | v3 studies by stage; `axis_manifold.py` is the AxisManifold layer |
| `src/holo_quant/qhkc_stream/` | simulated ether and the tuner |
| `src/holo_quant/qhkc_ibm/` | open IBM data and our own experiments on IBM processors |
| `src/holo_quant/qhkc_iqm/` | the experiments with separate pairs and triples on an IQM processor |
| `src/holo_quant/dream_link/` | the "picture in a dream" program |
| `configs/` | settings of the runs together with predictions written before the start |
| `reports/` | results: numbers, reports, figures |
| `docs/` | architecture, plans, protocols, conclusions: [index](docs/README.md); mostly in Russian, the IBM experiments also in English |
| `datasets/` | run data (not in git) and [external published data](datasets/external_qhkc/README.md) |
| `tests/` | tests |

Physics is separated from analysis: the data generator knows nothing about the analysis methods, and the methods never receive hidden labels. Tests check this.

## Installation and usage

Python 3.11 or newer.

```bash
git clone https://github.com/fishan/holo_quant.git
cd holo_quant
pip install -e ".[dev,analysis]"
pip install qutip torch scikit-learn     # for QHKC-sim v3 and its tests
python -m pytest                         # full set, several minutes
```

Without installing the package, set the path to the sources: `PYTHONPATH=src` before the command in bash or `$env:PYTHONPATH = "src"` in PowerShell.

### Stages 1–4

```bash
python -m holo_quant run all                                   # A, B, C, D with seed 42 -> datasets/
python -m holo_quant run A B --design blocks --encode          # plus 16384 vectors -> datasets/encoded/
python -m holo_quant prereg status                             # is the preregistration intact
python -m holo_quant decode                                    # confirmatory run E0-E4, about 25 minutes
python -m holo_quant decode --quick 40 40 --families E2_positive_controls   # exploratory, other seeds
```

### QHKC-sim v3

```bash
python -m holo_quant.qhkc_v3.stage_e --config configs/qhkc_sim_v3_stage_e.json --out reports/my_stage_e
```

An existing report is never overwritten. Stage E takes about 10 minutes on 4 cores, stage D about 25. Stage E stores its data in the `export_dir` of the settings file; for a repeat, name a new
folder there.

### Experiments on IBM processors

They need a separate environment with Qiskit. The simulator part works without an account:

```bash
python -m holo_quant.qhkc_ibm.series plan trial3 --device fake_kingston
python -m holo_quant.qhkc_ibm.series simulate trial3 --at 27.3    # artificial response at one frequency
```

The program sends jobs only on IBM's free plan, asks for confirmation and refuses if there is not enough free time left. The API key is stored by Qiskit in your user folder, never in the project.
[Step-by-step instructions](docs/qhkc_ibm/en/EXPERIMENT.md)

### "Picture in a dream"

A separate experiment with people. Does a sleeping person guess the picture another person looked at in the evening more often than by chance (25 %)? The choice of pictures is sealed with SHA-256
in advance, some nights are blind controls, and the result is computed once. It says nothing about the mechanism, quantum or not.

```bash
python -m holo_quant.dream_link pictures                                  # download 54 paintings, once
python -m holo_quant.dream_link setup proba --start 2027-01-01 --nights 6 --controls 2 --demo   # practice
python -m holo_quant.dream_link setup study1 --start 2027-01-10           # real study, 100 nights
```

Participants need only a browser. Dream records stay with the receiver, the program sends them nowhere. Read the [protocol](docs/dream_link/PROTOCOL.md) (in Russian) before starting.

## Research rules

- **Criteria come before the run.** Code and predictions are committed before the main run and not changed afterwards. Corrections made later are described openly. Failed predictions stay in the reports.
- **One seed, one data set.** In stages 1–4 the data repeat bit by bit.
- **Frozen:** `preregistration.yaml`, `preregistration.lock.json` and the stage 4 report do not change.
- **Only stage 4 is preregistered.** Everything else is exploratory. Stage 6 is planned; its confirmatory run has not been carried out.

## Limitations

1. The conclusions apply to the models and experiments described here. They do not prove that an unknown mechanism is impossible.
2. Both of our own experiments ran on one chip and with one kind of transformation. Effects smaller than about 0.1 % are not excluded.
3. Qubits on one chip can interact in ordinary ways. Only an experiment with separated particles can rule that out completely.
4. Agreement between independent programs lowers the risk of error but is not proof.
5. No licence has been chosen for the project code yet. External data have their own terms, stated next to the data.
