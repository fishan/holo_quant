# Can one particle hear what is done to the other? Open data from IBM quantum processors

[Русский оригинал](../README.md) · English translation. If the two differ, the Russian text is the reference.

The question: couple two qubits, change the setting of one and listen to the other. Does the second one show a signal, and does the signal need entanglement?

The measurements were made by other researchers (Poland, Spain) and are open. This is an independent re-analysis, protected against drift of the device and extended with new controls. The criteria were
committed before the calculation (`38502c3`) but **after** reading the papers and their tables. Numbers: [report.md](../../../reports/QHKC_ibm/report.md), checks made after the run:
[diagnostics_posthoc.txt](../../../reports/QHKC_ibm/diagnostics_posthoc.txt).

## Result

1. **The signal is real.** On all four processors of 2024 a qubit reacts to its neighbour's setting, with a shift of up to 5 %. Sometimes the neighbour's schedule can be read almost without errors.
2. **It does not need entanglement.** On the same qubits without entanglement the signal is just as strong (up to 3 %).
3. **It is a resonance.** The signal is strong when the qubit frequencies match and fades quickly with distance on the chip. This looks like ordinary physical coupling inside the chip.
4. **There is a weak signal that appears only with entanglement** (0.056 % against 0.009 %, 11 links of 26 against 0). It is fully described by a readout error of one qubit that depends on the
   outcome of the other.
5. **These data do not show a channel through entanglement itself.** They cannot rule it out completely either, see "Limitations".

7 of 8 predictions were fulfilled. I5 failed: foreign qubits, far from the listener, are not heard (0 links of 2400).

## Data

| Check | Pair | Distance on the chip |
|---|---|---|
| a | entangled | 2 steps |
| b | same qubits and final pulses, no entangling | 2 steps |
| c | not entangled | 4 steps |

The processors are ibm_kyoto, ibm_brisbane, ibm_sherbrooke and ibm_kyiv (2024), plus four series of 2025 with entangled pairs. Up to 30 million runs per setting. All published count differences of
2024 were reproduced exactly, to the last unit. The IonQ data of the second set were not analysed.

## Method

- **A link** is a listener and a speaker. We measure whether the share of zeros at the listener changes when the speaker's setting changes.
- **Drift does no harm.** The settings are shuffled inside every job, and only runs of the same job are compared. The error comes from the real scatter, not from the number of shots.
- **A sham speaker** is the schedule of another job. It is "heard" in 33 cases of 3200 with 32 expected, so the method does not invent signals.

## Tuning to a frequency

Mean shift at the listener:

| Frequency difference, MHz | entangled | not entangled |
|---|---|---|
| 0–3 | 1.95 % | 1.61 % |
| 3–10 | 0.50 % | 0.44 % |
| 10–30 | 0.09 % | 0.11 % |
| 30–100 | 0.065 % | not seen |
| 100 and more | 0.048 % | 0.012 % |

Below 10 MHz the signal falls with distance: 0.9–1.1 % at 2 steps, 0.08 % at 4 steps, not found for foreign pairs from 3 steps on (the comparison by distance was made after the run).

![Shift and frequency difference](../../../reports/QHKC_ibm/resonance.png)

So "tuning to the transmitter" really works here, but the qubits are connected by the chip, not by entanglement.

## The signal that exists only with entanglement

This is exactly what the channel we are looking for would look like: connected, it is heard; not connected, there is silence. So it was examined separately.

**The ordinary explanation.** The device misreads one qubit slightly more often when its neighbour gave a one. Without entanglement the neighbour's outcome does not depend on the setting, and there is no
shift. With entanglement the setting changes the **correlation**, and the error turns this into an apparent signal. What leaks across the chip is the neighbour's outcome, the very "key" without which
Bob's record cannot be read.

**The mark.** The shift must be proportional to the change of the correlation, with one coefficient per link.

| Assumption | chi-square | degrees of freedom |
|---|---|---|
| no shift | 1096 | 52 |
| the listener hears the setting equally at both of its own settings | 854 | 26 |
| the shift is proportional to the change of the correlation | **12** | 26 |

Nothing is left after subtraction. (The check of all pairs together was made after the run; for single pairs it was criterion I7.)

**Do such errors really exist?** Yes: several of the same pairs show an extra correlation of outcomes without entanglement, the same at all four settings (up to 0.6 %).

**What failed.** I tried to predict the size of the signal from these runs without entanglement, assuming that only zeros are misread. The prediction was rejected. In general, entangled pairs give the
sum of two kinds of errors and unentangled ones the difference, so one cannot be derived from the other. The size of the coefficients has no independent confirmation.

## New processors

| Series of 2025 (entangled) | reliable links of 12 | largest shift |
|---|---|---|
| ibm_sherbrooke | 2 | 0.77 % |
| ibm_brisbane | 3 | 0.09 % |
| ibm_torino | 0 | 0.04 % |
| ibm_kingston | 0 | 0.03 % (within the noise) |

On ibm_kingston there is entanglement (the authors found a violation of the Bell inequality in all groups) and no signal: the mean shift after subtracting the noise is 0.001 %. If entanglement itself
created the channel, it would be here too.

## Limitations

1. The qubits sit within centimetres of each other and a measurement lasts more than a microsecond. Ordinary coupling between them is always possible, so such experiments **cannot prove** a channel
   through entanglement. They can only narrow the place to look for it.
2. An unknown effect with exactly the same pattern, proportional to the correlation, cannot be told from a readout error with these data.
3. The frequencies come from one calibration and may have differed slightly on the day. For torino and kingston they are not published.
4. The order of single shots is not published, so the tuner from [qhkc_stream](../../qhkc_stream/README.md) cannot be used on these data.

## What an experiment of our own needed

The experiment was carried out by this scheme, with no signal: [result](EXPERIMENT.md).

Comparing "with connection minus without connection" is not enough, because the readout error passes through it. Four more controls are needed:

1. **Do not measure the first particle at all.** The error that depends on its outcome disappears, a real channel would stay. This is the main control.
2. **Measure the first particle later than the second**, the same check by other means.
3. **Calibrate the readout** on the states 00, 01, 10, 11 in the same jobs.
4. **Take qubits with different frequencies and far from each other** to remove the resonance.

## Running it

```bash
python -m holo_quant.qhkc_ibm.fetch                                                   # 24 MB from Zenodo, MD5 check
python -m holo_quant.qhkc_ibm.study --config configs/qhkc_ibm.json --out reports/my_ibm   # about 15 seconds
python -m holo_quant.qhkc_ibm.diagnostics
```

## Sources

- T. Rybotycki, T. Białecki, J. Batle, A. Bednorz, *Violation of no-signaling on a public quantum computer*, [arXiv:2409.11348](https://arxiv.org/abs/2409.11348),
  data [10.5281/zenodo.13771265](https://doi.org/10.5281/zenodo.13771265).
- A. Bednorz, J. Batle, T. Białecki, J. Korbicz, *Closing objectivity loophole in Bell tests on a public quantum computer*,
  [arXiv:2506.08940](https://arxiv.org/abs/2506.08940), data [10.5281/zenodo.15633320](https://doi.org/10.5281/zenodo.15633320).
- The independent re-analysis [asaptf/nosignal-reanalysis](https://github.com/asaptf/nosignal-reanalysis) pointed out the resonant exchange and the readout errors far from resonance before us. Its code was
  not used.
