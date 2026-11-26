# QHKC: интерфейсы

Все массивы, которые получает Боб, только для чтения (`setflags(write=False)`).

## Ключи — `keys.py`

```python
KEY_DOMAIN = "holo_quant/qhkc/binary-key/v1"
chip_sequence(key_seed, name, length, balanced=True) -> np.ndarray[int8]        # ±1, read-only
make_keys(key_seed, length, *, max_cross=None, balanced=True, prefix="K") -> BinaryKeys
BinaryKeys(k0, k1, key_seed, names=("K0", "K1"))
    .length  .chips(symbol)  .cross_correlation()  .fingerprint()  .describe()
```

## Запись Боба и протокол — `view.py`

```python
BobView(slot: int64[N], basis: uint8[N], outcome: int8[N] (±1), basis_catalog: tuple[str], synthetic=False)
    FIELDS = ("slot", "basis", "outcome", "basis_catalog", "synthetic");  len(view);  .to_arrays()
Protocol(keys: BinaryKeys, n_slots: int, bob_bases=("X", "Y", "Z"))
    .frame_length (= L)  .n_frames  .chip_of(symbol, slots)
require_view(obj) -> BobView          # LeakageError для любого другого типа
```

`synthetic=True` ставится **только** синтетическим позитивным контролем.

## Операции — `operations.py`

```python
Instrument(name, outcomes: tuple[tuple[Kraus, ...], ...], qubit=0)
    .n_outcomes  .completeness_error()  .superoperators() -> (n_out, 16, 16)  .channel_superoperator()
unitary(name, u, qubit=0); channel(name, kraus, qubit=0); projective(name, basis, qubit=0); weak(name, basis, eta, qubit=0)
ALICE_FAMILIES: {"rotation", "flip", "projective", "weak", "dephasing", "amplitude_damping"}
SENSITIVITY_FAMILIES: {"bob_side_damping", "bob_side_rotation"}        # кубит Боба, только контроль
chip_instruments(family, params=None, *, sensitivity=False) -> (idle, chip_plus, chip_minus)
bob_measurements(bases, eta=1.0) -> tuple[Instrument]
source_state(kind="phi_plus", alpha=π/4, werner_p=0.0) -> ρ (4×4, read-only)
```

## Программы и симуляция — `model.py`

```python
AliceProgram(scenario, symbols[n_frames] (−1 idle / 0 / 1), active[N], chip[N])  .instrument_index()
make_program(protocol, scenario, symbols, active=None)
program_idle(p)                      # C0
program_constant(p, 0 | 1)           # C1 / C2
program_switching(p, (0, 0, 1, 1))   # C3
program_window(p, symbol, start, stop)   # C4
program_random(p, rng)               # C5
PhysicsConfig(model="pair_stream"|"register", source, alpha, werner_p, family, family_params,
              sensitivity=False, order="alice_first"|"bob_first", bob_eta=1.0, refresh=0,
              bob_schedule="random"|"cyclic"|"fixed:<basis>", readout_flip=0.0)
simulate(protocol, program, cfg, streams: RngStreams, series_id="series") -> SeriesRecord
SeriesRecord(bob: BobView, hidden: HiddenRecord)
HiddenRecord(program, instrument[N], alice_outcome[N] (±1, 0 = нет исхода), config, series_id)
joint_table(rho0, alice_instruments, bob_instruments) -> P[j, β, k, b]
```

## Точный расчёт — `exact.py`

```python
sequence_law(rho0, alice_steps, bob_steps, *, order, refresh, alice_readout=None) -> (probs, a_labels, b_labels)
marginal(probs, labels) -> {history: p};  total_variation(p, q);  bob_marginal_invariance(rho0, instruments)
no_signalling_check(cfg, protocol, n_steps=6) -> {bob_law_max_tv, joint_law_tv_K0_vs_K1,
    joint_law_tv_chip_plus_vs_minus, bob_marginal_max_shift, probability_total, programs, histories, n_steps}
```

## Декодеры Боба — `decoders.py`

Вход: только `BobView` и `Protocol`.

```python
chip_products(view, protocol, symbol)          # z_i = b_i K_symbol(i)
series_features(view, protocol) -> dict        # mf_delta, marginal_mean, S0[β], S1[β], mf_delta[β], marginal[β], mf_energy, mf_presence
DIRECT_SCORES = ("mf_delta", "mf_energy", "mf_presence", "marginal_mean")
score_series(views, protocol) -> {score: array};  feature_matrix(views, protocol)
RidgeLogistic(ridge=1.0, max_iter=50).fit(x, y).score(x)
chip_profile(view, protocol)                   # без ключа: среднее исхода по (базис, позиция в кадре)
HoloCubeDecoder(dimension=2048, codebook_seed=11, scale=2.0).fit(profiles, y).score(profiles)
cusum(z, eps);  onset_statistic(view, protocol, eps);  detect_onset(view, protocol, eps, threshold)
decode_frames(view, protocol) -> (ΔS_f, symbol_f);  transitions(symbols)
```

## Контроли — `controls.py`

```python
plant_signal(view, program, eps, rng) -> BobView(synthetic=True)          # SYNTHETIC
orthogonal_decoys(keys, key_seed) -> BinaryKeys;  decoy_protocol(protocol, key_seed, orthogonal=True)
shuffle_within_frames(view, protocol, rng) -> BobView
two_party_scores(record, protocol, bob_basis="Z") -> {T0, T1, delta, n}    # ORACLE: исходы Алисы
```

## Ключевой HoloCube — `key_holocube.py` (KH-v1, [KEY_HOLOCUBE.md](KEY_HOLOCUBE.md))

Вход: только `BobView` (каталог базисов = `Protocol.bob_bases`) и `Protocol`.

```python
KeyHoloCubeConfig(dimension=16384, codebook_seed=1, response="correlation" | "inner",
                  codebook_kind="random" | "orthogonal", tie_tolerance=0.0)     # неизменяемая
HolographicCodebook(config, n_bases, frame_length).superpose(counts) -> (..., D);  .atom(beta, p)
cell_counts(view, protocol) -> (nb, L)                  # c[β, p] = сумма исходов в ячейке
dec = KeyHoloCubeDecoder(protocol, config=None, codebook=None)   # H_0, H_1 → два куба CubePair, без обучения
dec.key_holograms, dec.prototypes, dec.key_norms, dec.pair, dec.fingerprint()
dec.reset(); dec.observe(view); dec.hologram(); dec.result()     # накопление одного испытания
dec.decode(view) -> {s0, s1, delta, symbol, margin, tie, valid, n}
dec.decode_many(views); dec.holograms(views) -> (R, n); dec.retrieve(R, n); dec.frames(view)
```

## Аудит — `leakage.py`

```python
audit_key_decoder(decoder, record, others) -> [problems]           # KH-v1
audit_view(view); audit_arrays(arrays); audit_imports(sources=None); audit_signatures()
audit_invariance(record, protocol); audit_clock(protocol, cfg, streams_factory)
audit_common_randomness(protocol, cfg, streams_factory) -> {differing_outcomes, n, identical}
run_audit(protocol, cfg, streams_factory) -> {checks, common_randomness, passed}
```

## Статистика — `stats.py`

```python
auc_summary(scores, labels, delta=0.1) -> {auc, ci95, p_two_sided, n, null_se, chance_equivalent, delta}
rate_summary(k, n, p0=0.5) -> {k, n, rate, ci95, p_two_sided_vs}
holm(pvalues)
decision_summary(symbols, labels) -> {confusion, n, accuracy, bit_error_rate, fpr, fnr, fisher_p_independence}
roc_points(scores, labels);  separation(scores, labels) -> {mean, sd, d_prime, quantiles}
delong(scores_list, labels) -> (aucs, cov)
paired_comparison(scores_a, scores_b, symbols_a, symbols_b, labels, rng, n_boot=2000, delta=0.01)
    -> {auc, delta_auc, delta_auc_sd, delta_auc_ci95, delong_p, bootstrap_ci95, equivalent, accuracy,
        delta_accuracy, mcnemar {only_a_correct, only_b_correct, p}, agreement, score_correlation, n}
```

Раннер KH-v1 — `key_holocube_experiment.py`:

```
python -m holo_quant.qhkc.key_holocube_experiment [--config configs/qhkc_key_holocube_v1.json] [--out reports] [--quick] [--overwrite]
```

Результаты: `reports/QHKC_key_holocube_v1/kh_results.json` (ключи верхнего уровня: `status`, `provenance`,
`config`, `keys`, `decoders`, `a_priori`, `A_audit`, `X_exact`, `pooled`, `integrity`, `runtime_seconds`) и
`kh_report.md`. Если каталог не пуст, раннер отказывается писать в него.

## Раннер и CLI — `experiments.py`, `__main__.py`

```python
Runner(config: dict | None, log=print).run() -> dict      # слияние с DEFAULT_CONFIG; seed ∈ 5101..5199
physics_family(res);  save(res, out_dir) -> {results, report};  report_markdown(res)
```

```
python -m holo_quant.qhkc [--seed 5101] [--out reports] [--quick]
```

## Файлы результатов

- `reports/QHKC_{exploratory|quick}_s<seed>/qhkc_results.json`. Ключи верхнего уровня:
  - `status`, `config`, `keys`
  - `X_exact`, `L_audit`, `E1_discrimination`, `P_N_controls`, `S_sensitivity`, `J_two_party`,
    `E3_sequences`, `E4_onset`
  - `physics_family`, `runtime_seconds`
- `qhkc_report.md` — генерируемая сводка.
- `README.md` — ручной анализ.

Записи серий (`BobView`, `HiddenRecord`) на диск **не пишутся**. В результатах только агрегаты.
