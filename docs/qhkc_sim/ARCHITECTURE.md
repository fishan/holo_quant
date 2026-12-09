# QHKC-sim (v2): архитектура и спецификация модулей

Пакет `src/holo_quant/qhkc_sim/`. Модель v1 (`holo_quant.quantum`, `holo_quant.qhkc.model / operations /
exact`) не изменяется.

## 0. Принципы

1. **Никаких встроенных выводов.** No-signalling, сохранение ρ_B, марковость не зашиты в код. Это вычисляемые и
   тестируемые свойства. Код не знает, какой ответ «правильный».
2. **Физическое воздействие ≠ выбор измерения ≠ изменение коэффициентов.**
   - Воздействие — оператор или генератор на подсистеме.
   - Измерение — инструмент.
   - Корреляции вычисляются из состояния, а не задаются.
3. **Локальность — это свойство, которое проверяется.** Протокол стороны может содержать только операторы на её
   подсистемах (`Protocol.check_locality`). Нелокальные члены (H_AB, общее окружение) допустимы, но **помечаются**
   как физические каналы.
4. **Альтернативные модели** реализуют тот же интерфейс и **объявляют** предпосылки:
   `premises`, `linear: bool`, `references`.
5. Каждая формула в коде имеет ссылку на источник (докстринг) и аналитический тест, где решение известно.
6. Точность: complex128; допуски физичности 10⁻¹⁰. Тесты различают численную ошибку (10⁻¹²), погрешность
   усечения (явно оцениваемую) и статистическую погрешность Монте-Карло (σ = √(p(1 − p)/N)).

## 1. Соглашения

- Пространство: упорядоченные именованные подсистемы `Space((("A", 2), ("B", 2), ("M", 3)))`.
  Порядок тензорного произведения — порядок перечисления, первый множитель старший (как в v1).
- Матрица плотности хранится как (D, D). Для операций она переформатируется в тензор (d₁, …, d_n, d₁, …, d_n);
  операторы на подмножестве подсистем применяются свёрткой (tensordot), без построения D × D операторов.
- Векторизация row-major (как в v1): vec(A X B) = (A ⊗ Bᵀ) vec(X). Отсюда:
  - vec(K ρ K†) = (K ⊗ K*) vec(ρ);
  - лиувиллиан −i[H, ·] → −i(H ⊗ I − I ⊗ Hᵀ);
  - L · L† → L ⊗ L*;
  - L†L · → (L†L) ⊗ I;
  - · L†L → I ⊗ (L†L)ᵀ.
- Чой (вход первым): J(Φ) = Σ_ij |i⟩⟨j| ⊗ Φ(|i⟩⟨j|), ненормированная (Tr J = d_in).
- Исход 0 проективного измерения кубита ↔ собственное значение +1 (как в v1).
- ħ = 1; время и частоты — в согласованных безразмерных единицах.

## 2. Модули

| Модуль | Этап | Содержимое |
|---|---|---|
| `space.py` | S1 | `Space`: имена, размерности, оси, тензорное произведение, подпространства |
| `linalg.py` | S1 | свёртки оператора с подсистемами, частичный след (einsum), частичное транспонирование, проверки физичности |
| `operators.py` | S1 | Паули, σ±, вращения, SWAP, проекторы; бозонные a, a†, n (усечение n_max) |
| `state.py` | S1 | `DensityMatrix`, `StateVector` (QuantumState) |
| `states.py` | S1 | Белл, Вернер, частично запутанные, произведения, GHZ, состояния Блоха, случайные (Хаар / Гинибр) |
| `channels.py` | S1 | `Channel` (Краус ↔ Чой ↔ супероператор, CPTP-проверка, композиция, тензор), `Instrument`, библиотека каналов |
| `measurement.py` | S1 | проективные, POVM (трин, SIC), слабые, последовательные; выборка с `RngStreams`; записи с отметками времени (QuantumMeasurement) |
| `correlations.py` | S1 | энтропии, I(A:B), согласованность, негативность, тензор T, CHSH (оптимальный и при заданных осях), совместные распределения, ковариация, расстояния, различимость Боба (CorrelationAnalyzer) |
| `dynamics.py` | S2 | `Hamiltonian` (статические и t-зависимые члены), унитарный пропагатор, `Lindbladian`, пропагаторы (expm, разреженный expm_multiply, ОДУ), BLP (QuantumDynamics) |
| `environment.py` | S2 | термическая релаксация (T1, T2, n̄), бозонные моды, псевдомода (точный затухающий Джейнс–Каммингс), общая мода для A и B (QuantumEnvironment) |
| `interaction.py` | S2 | импульсы (форма, амплитуда, длительность, ось, расстройка, фаза), связь A–B, `TimedOperation`, `Protocol` с проверкой локальности (QuantumInteraction) |
| `evolution.py` | S2, S3 | `Scenario` и исполнитель: эволюция между событиями, события (инструменты, каналы), неселективный и селективный (дерево историй) режимы; S3: дерево историй во все моменты (`history_trajectory`), среднее и условные состояния по записи стороны, неселективное отображение сценария между двумя моментами (`segment_superoperator`) |
| `process_tensor.py` | S2, S3 | `DilatedProcess`: прямая симуляция многошаговых воздействий, Чой процесс-тензора Υ, link product, мера памяти, причинный разрыв; S3: процесс одной стороны из целого сценария (`from_scenario`; действия другой стороны — внутри шагов) |
| `analysis.py` | S3 | `AliceBobStudy`: ρ(t), ρ_AB(t), ρ_B(t) по выборам действующей стороны, статистика наблюдателя по каталогу измерений, совместная статистика, корреляции, информация в записях, steering, Холево; классификация эффекта; контроли (`product_of_marginals`, `mirror`); процесс-тензоры по выборам (`process_tensors`, `multi_time_signalling`) |
| `sampling.py` | S3 | совместный закон исходов из дерева историй, выборка (обратная функция распределения), χ²-согласие с точным законом, независимые потоки по (seed, имена) |
| `bridge.py` | S3 | единственный адаптер к v1: поток пар с ключом → `qhkc.view.BobView`; декодеры MF и KH v1, AUC |
| `models/` | S3, S4 | `PhysicalModel` (имя, предпосылки, линейность, источники, `branches`), `StandardQM`; S4 — альтернативные модели |
| `studies/` | S3 | исполнители экспериментов (читают конфигурацию, пишут отчёты; физика их не импортирует) |
| `comparator.py` | S4 | `ModelComparator`: один сценарий — много моделей; таблица локальных и совместных величин (перенесён в S4: в S3 одна модель) |
| `categories.py` (аудит) | аудит | `Channel`, три категории экспериментов; каналы сценария — `Scenario.party_connections` (граф динамики) |
| `models/` (S4) | S4 | `collapse.py` (GRW / CSL-эффективно + QSD-раскрутка), `nonlinear.py` (вайнберговского типа), `hidden_variable.py` (Toner–Bacon: явный бит A → B, категория 3; бит можно перерезать), `gpt.py` (двудольные ящики) |
| `tn.py` | S5 | MPS / MPO для моделей столкновений и длинных процесс-тензоров (по необходимости) |
| `export.py` | S6 | экспорт для Vectron: временные ряды, последовательности воздействий, тензоры корреляций, метаданные модели |

## 3. Интерфейсы (S1–S2)

```python
Space(subsystems)                                   # (("A", 2), ("B", 2))
  .names .dims .dim .index(name) .axes(names) .keep(names) .without(names) .replace(name, dim) + other

DensityMatrix(matrix, space, validate=True)
  .pure(psi, space) .maximally_mixed(space) .tensor(other)
  .ptrace(keep) .apply_unitary(U, on) .apply_kraus(kraus, on) .apply_channel(channel, on)
  .apply_superoperator(S, on) .expectation(op, on) .probabilities(effects, on)
  .purity() .entropy(base=2) .eigenvalues() .physicality() -> {hermiticity, trace, min_eigenvalue}
StateVector(psi, space)  .to_density() .apply_unitary(U, on) .expectation(op, on)

Channel(kraus, name)                                # d_out x d_in operators
  .d_in .d_out .choi() .superoperator() .apply(matrix)
  .is_completely_positive() .is_trace_preserving() .then(other) .tensor(other)
  Channel.from_choi(J, d_in, d_out)  Channel.from_superoperator(S, d_in, d_out)
Instrument(branches, labels)                        # branch = Channel (CP, trace non-increasing)
  .effects() .channel() .probabilities(rho, on) .update(rho, outcome, on)

measurement: projective(vectors | observable) pauli_measurement(n) povm(effects) weak(n, eta)
             trine() sic() sample(rho, instrument, on, rng) -> (outcome, post_state)
             MeasurementRecord(time, party, setting, outcome)

correlations: entropy mutual_information conditional_entropy concurrence negativity log_negativity
              correlation_tensor chsh_max chsh_value joint_distribution classical_mutual_information
              covariance trace_distance fidelity distinguishability

Hamiltonian(space, terms)            # term = (coefficient: float | f(t), operator, on)
  .matrix(t) .time_dependent .plus(other)
unitary_propagator(H, t0, t1, steps)
Lindbladian(hamiltonian, dissipators)  # dissipator = (rate: float | f(t) >= 0, L, on)
  .superoperator(t) .propagator(t0, t1, steps) .evolve(rho, times, method)
blp_measure(states_1(t), states_2(t))

environment: thermal_relaxation(on, T1, T2, n_th) bosonic_mode(name, n_max) pseudomode(...) shared_mode(...)
interaction: Pulse(shape, amplitude, t_start, duration, axis, detuning, phase) .envelope(t) .area() .terms(on)
             exchange_coupling(J, a, b, kind)   TimedOperation(time, operation, on, party)
             Protocol(party, subsystems, pulses, operations) .check_locality()
evolution:   Scenario(space, initial, hamiltonian, dissipators, protocols, couplings)
             run(scenario, times) -> trajectory;  histories(scenario) -> [(outcomes, p, state)]
process_tensor: DilatedProcess(system, environment, initial, steps)
             .output(interventions) .choi() .predict(choi, interventions)
             memory(choi) -> total correlation;  causal_break(...)
```

## 4. Уравнения, используемые в коде (S1–S2)

| Где | Уравнение | Источник |
|---|---|---|
| частичный след | (Tr_X ρ)_{y y′} = Σ_x ρ_{xy, xy′} | Nielsen, Chuang 2010, §2.4.3 |
| канал | Φ(ρ) = Σ K ρ K†; CP ⇔ J ≥ 0; TP ⇔ Tr_out J = I | Kraus 1983; Choi 1975 |
| Краус из Чоя | J = Σ λ_k \|v_k⟩⟨v_k\| → K_k = √λ_k · unvec(v_k) | Choi 1975 |
| инструмент | p_k = Tr Φ_k(ρ), ρ_k = Φ_k(ρ)/p_k | Davies, Lewis 1970 |
| слабое измерение | M_± = √((I ± η n·σ)/2) | Jacobs, Steck 2006 |
| SIC (кубит) | E_k = ½ · ½(I + n_k·σ), n_k — вершины тетраэдра | Renes et al. 2004 |
| энтропия | S(ρ) = −Tr ρ log₂ ρ; I(A:B) = S_A + S_B − S_AB | Nielsen, Chuang 2010, §11 |
| согласованность | C = max(0, λ₁ − λ₂ − λ₃ − λ₄), λ_i — корни собственных значений ρ ρ̃ | Wootters 1998 |
| негативность | N = (‖ρ^{T_A}‖₁ − 1)/2 | Vidal, Werner 2002 |
| CHSH max | B_max = 2√(t₁ + t₂), t₁, t₂ — два наибольших собственных значения TᵀT | Horodecki 1995 |
| различимость | P_succ = ½(1 + ½‖ρ − σ‖₁) | Helstrom 1976 |
| фон Нейман / Линдблад | dρ/dt = −i[H, ρ] + Σ γ (LρL† − ½{L†L, ρ}) | Lindblad 1976; GKS 1976 |
| T1, T2, n̄ | L₋ = σ₋ (γ₁(n̄+1)), L₊ = σ₊ (γ₁n̄), L_φ = σ_z (γ_φ/2) | Breuer, Petruccione 2002, §3.4 |
| псевдомода | H = Ω(σ₊a + σ₋a†), L = √(2λ) a, Ω² = γ₀λ/2 → G(t) | Garraway 1997; Breuer, Petruccione 2002, §10.1 |
| BLP | N = max ∫_{σ>0} σ(t) dt, σ = d/dt D(ρ₁(t), ρ₂(t)) | Breuer, Laine, Piilo 2009 |
| импульс | H(t) = ½ Ω(t)(cos φ σ_x + sin φ σ_y) + ½ Δ σ_z (система вращения) | Allen, Eberly 1975 |
| процесс-тензор | Υ: SWAP с половиной \|Φ⁺⟩ в каждый момент; ρ_out = d^k Tr[(⊗ C_jᵀ ⊗ I) Υ] | Pollock et al. 2018; Chiribella et al. 2009 |
| память | M = S(Υ ‖ ⊗_j Υ_j) = Σ_j S(Υ_j) − S(Υ); M = 0 ⇔ марковость | Pollock et al. 2018 (PRL) |

## 5. Alice → Bob (S3): что вычисляется

Для каждого сценария и каждого выбора Алисы x (тип, интенсивность, длительность, последовательность):

1. ρ_AB^x(t) — совместное состояние; Δ_AB(t) = max_{x, x′} D_tr(ρ_AB^x, ρ_AB^{x′}).
2. ρ_B^x(t) — редуцированное; **Δ_B(t) = max D_tr(ρ_B^x, ρ_B^{x′})**. Это верхняя граница выигрыша Боба при
   однократном различении (Хелстром) для любого его измерения.
3. P^x(b | β) для заданных измерений Боба (проективных, POVM, слабых, последовательных).
4. Корреляции C^x(t): T_ij, CHSH, I(A:B), условные состояния Боба при исходе Алисы. Их видно только при
   сравнении данных.
5. Классификация: изменилось ли ρ_AB; изменилось ли ρ_B; изменилась ли статистика Боба; изменились ли
   корреляции. Каждый пункт — отдельный флаг с численной величиной и допуском.
6. Контроли:
   - то же с произведением состояний (без запутанности);
   - без H_AB и общего окружения;
   - сенситивный контроль (операция на B), чтобы показать, что детектор видит эффект, когда он есть.

Реализация (S3): величины d_full, d_ab, d_alice, d_bob, TV статистики Боба по каталогу (Паули, наклонные
оси, слабое, трин, SIC), граница Хелстрома, TV совместной статистики (Паули × Паули), ΔT, ΔCHSH, ΔI,
Δ согласованности, информация «запись Алисы : исход Боба», steering и проверка разложения
Σ p(a) ρ_B|a = ρ_B — `analysis.py`; многовременная проверка — процесс-тензор Боба при каждом выборе Алисы.
Классификация: `no_change`, `joint_only`, `observer_own_action`, `observer_changed_via_flagged_channel`,
`observer_changed_WITHOUT_flagged_channel` (последнее означало бы эффект без физического канала — в стандартной
КМ не ожидается и проверяется тестовой «протекающей» моделью). Эксперименты и результаты —
`reports/QHKC_sim_S3/`.

## 6. Альтернативные модели (S4): единый интерфейс

```python
class PhysicalModel(ABC):             # models/base.py (реализовано в S3)
    name: str
    premises: tuple[str, ...]        # явные физические предпосылки
    linear: bool                     # линейна ли динамика по rho
    references: tuple[str, ...]
    def branches(self, scenario, times) -> list[list[Branch]]   # дерево исходов в каждый момент
```

Анализатор S3 получает от модели только дерево исходов (вероятности и условные состояния), поэтому одна и та
же проверка применима к любой модели: модель не может «сообщить» сигнал, она может только дать состояния.
Модели, которые не описываются матрицей плотности (GPT-ящики, скрытые параметры), сравниваются на уровне
поведения p(a, b | x, y) и маргиналов.

Стандартная КМ (S1–S3) — модель `standard`. `ModelComparator` запускает один `Scenario` на нескольких моделях и
сравнивает Δ_B, статистику Боба и корреляции.

## 7. Vectron (S6): только анализ

`export.py` пишет набор массивов и манифест:
- временные ряды наблюдений Боба (и Алисы — отдельно, помечено);
- последовательности воздействий;
- тензоры корреляций по времени;
- локальные и совместные статистики;
- идентификатор модели и её предпосылки.

Анализ выполняется существующим адаптером `holographic/vectron.py` или внешним движком. Результаты Vectron
**никогда не подаются обратно** в симулятор: зависимость однонаправленная, это проверяется тестом импорта.

## 8. Производительность и размерность

| Приём | Когда | Статус |
|---|---|---|
| свёртки по подсистемам вместо D × D операторов | всегда | S1 |
| супероператор + expm | D ≤ 16 (супероператор 256 × 256) | S2 |
| разреженный лиувиллиан + `expm_multiply` | D до ≈ 64–128 | S2 |
| ОДУ для ρ (без супероператора), t-зависимые члены | любые D с умеренным числом шагов | S2 |
| состояние-вектор вместо ρ для замкнутых систем | чистые состояния | S1 |
| стохастическая раскрутка (квантовые скачки) | большие D: ρ заменяется ансамблем векторов | S4–S5 |
| MPS / MPO (TEBD, TEMPO, процесс-тензор как MPO) | цепочки, модели столкновений, длинные процессы | S5 — по необходимости |
| GPU | на этой машине CUDA нет (torch только CPU); бэкенд оставлен заменяемым | не планируется сейчас |

Корректность важнее скорости: любая ускоренная ветка сверяется с плотной на малых размерностях.
