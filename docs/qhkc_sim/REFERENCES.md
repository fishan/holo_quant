# QHKC-sim: первоисточники

Ссылки, на которые опираются формулы кода (докстринги модулей) и разделы [FORMALISMS.md](FORMALISMS.md).

## Основы: состояния, каналы, измерения

- M. A. Nielsen, I. L. Chuang. *Quantum Computation and Quantum Information*, 10th anniv. ed., Cambridge UP, 2010.
  Гл. 2 (матрица плотности, частичный след), 8 (каналы, операторы Крауса), 9 (расстояния), 11 (энтропия).
- K. Kraus. *States, Effects, and Operations*. Lecture Notes in Physics 190, Springer, 1983.
- M.-D. Choi. Completely positive linear maps on complex matrices. *Linear Algebra Appl.* **10**, 285 (1975).
- A. Jamiołkowski. Linear transformations which preserve trace and positive semidefiniteness of operators.
  *Rep. Math. Phys.* **3**, 275 (1972).
- E. B. Davies, J. T. Lewis. An operational approach to quantum probability. *Commun. Math. Phys.* **17**, 239 (1970).
- E. B. Davies. *Quantum Theory of Open Systems*. Academic Press, 1976.
- A. Peres. *Quantum Theory: Concepts and Methods*. Kluwer, 1993.
- J. M. Renes, R. Blume-Kohout, A. J. Scott, C. M. Caves. Symmetric informationally complete quantum
  measurements. *J. Math. Phys.* **45**, 2171 (2004).
- C. W. Helstrom. *Quantum Detection and Estimation Theory*. Academic Press, 1976.
- Y. Aharonov, D. Z. Albert, L. Vaidman. *Phys. Rev. Lett.* **60**, 1351 (1988).
- K. Jacobs, D. A. Steck. A straightforward introduction to continuous quantum measurement.
  *Contemp. Phys.* **47**, 279 (2006).

## Корреляции и запутанность

- J. F. Clauser, M. A. Horne, A. Shimony, R. A. Holt. *Phys. Rev. Lett.* **23**, 880 (1969).
- B. S. Cirel'son (Tsirelson). Quantum generalizations of Bell's inequality. *Lett. Math. Phys.* **4**, 93 (1980).
- R. Horodecki, P. Horodecki, M. Horodecki. Violating Bell inequality by mixed spin-1/2 states: necessary and
  sufficient condition. *Phys. Lett. A* **200**, 340 (1995).
- R. F. Werner. *Phys. Rev. A* **40**, 4277 (1989).
- W. K. Wootters. Entanglement of formation of an arbitrary state of two qubits. *Phys. Rev. Lett.* **80**, 2245 (1998).
- A. Peres. Separability criterion for density matrices. *Phys. Rev. Lett.* **77**, 1413 (1996).
- G. Vidal, R. F. Werner. Computable measure of entanglement. *Phys. Rev. A* **65**, 032314 (2002).
- А. С. Холево. Некоторые оценки для количества информации, передаваемого квантовым каналом связи.
  *Пробл. передачи информ.* **9**(3), 3 (1973) (граница Холево, используется в S3).
- E. Schrödinger. Probability relations between separated systems. *Proc. Camb. Phil. Soc.* **32**, 446 (1936)
  (steering: условные состояния Боба при исходе Алисы).

## No-signalling

- P. H. Eberhard. *Nuovo Cimento B* **46**, 392 (1978).
- G. C. Ghirardi, A. Rimini, T. Weber. A general argument against superluminal transmission through the quantum
  mechanical measurement process. *Lett. Nuovo Cimento* **27**, 293 (1980).
- J. Kofler, Č. Brukner. Condition for macroscopic realism beyond the Leggett–Garg inequalities.
  *Phys. Rev. A* **87**, 052115 (2013) («no-signalling in time»).

## Открытые системы и не-марковость

- V. Gorini, A. Kossakowski, E. C. G. Sudarshan. *J. Math. Phys.* **17**, 821 (1976).
- G. Lindblad. On the generators of quantum dynamical semigroups. *Commun. Math. Phys.* **48**, 119 (1976).
- H.-P. Breuer, F. Petruccione. *The Theory of Open Quantum Systems*. Oxford UP, 2002
  (§3.4 — тепловое окружение; §10.1 — затухающий Джейнс–Каммингс).
- B. M. Garraway. Nonperturbative decay of an atomic system in a cavity. *Phys. Rev. A* **55**, 2290 (1997).
- H.-P. Breuer, E.-M. Laine, J. Piilo. Measure for the degree of non-Markovian behavior of quantum processes in
  open systems. *Phys. Rev. Lett.* **103**, 210401 (2009).
- Á. Rivas, S. F. Huelga, M. B. Plenio. Quantum non-Markovianity: characterization, quantification and detection.
  *Rep. Prog. Phys.* **77**, 094001 (2014).
- F. Ciccarello, S. Lorenzo, V. Giovannetti, G. M. Palma. Quantum collision models: open system dynamics from
  repeated interactions. *Phys. Rep.* **954**, 1 (2022).
- L. Allen, J. H. Eberly. *Optical Resonance and Two-Level Atoms*. Wiley, 1975.

## Процесс-тензор и квантовые гребёнки

- G. Chiribella, G. M. D'Ariano, P. Perinotti. Quantum circuit architecture. *Phys. Rev. Lett.* **101**, 060401 (2008).
- G. Chiribella, G. M. D'Ariano, P. Perinotti. Theoretical framework for quantum networks.
  *Phys. Rev. A* **80**, 022339 (2009).
- F. A. Pollock, C. Rodríguez-Rosario, T. Frauenheim, M. Paternostro, K. Modi. Non-Markovian quantum processes:
  complete framework and efficient characterization. *Phys. Rev. A* **97**, 012127 (2018).
- F. A. Pollock, C. Rodríguez-Rosario, T. Frauenheim, M. Paternostro, K. Modi. Operational Markov condition for
  quantum processes. *Phys. Rev. Lett.* **120**, 040405 (2018).
- S. Milz, K. Modi. Quantum stochastic processes and quantum non-Markovian phenomena. *PRX Quantum* **2**,
  030201 (2021).
- M. R. Jørgensen, F. A. Pollock. Exploiting the causal tensor network structure of quantum processes to
  efficiently simulate non-Markovian path integrals. *Phys. Rev. Lett.* **123**, 240602 (2019).
- A. Strathearn, P. Kirton, D. Kilda, J. Keeling, B. W. Lovett. Efficient non-Markovian quantum dynamics using
  time-evolving matrix product operators. *Nat. Commun.* **9**, 3322 (2018).

## Обобщённые вероятностные теории

- L. Hardy. Quantum theory from five reasonable axioms. arXiv:quant-ph/0101012 (2001).
- J. Barrett. Information processing in generalized probabilistic theories. *Phys. Rev. A* **75**, 032304 (2007).
- S. Popescu, D. Rohrlich. Quantum nonlocality as an axiom. *Found. Phys.* **24**, 379 (1994).
- M. Pawłowski et al. Information causality as a physical principle. *Nature* **461**, 1101 (2009).

## Альтернативные модели

- D. Bohm. *Phys. Rev.* **85**, 166 и 180 (1952).
- D. Dürr, S. Goldstein, N. Zanghì. Quantum equilibrium and the origin of absolute uncertainty.
  *J. Stat. Phys.* **67**, 843 (1992).
- A. Valentini. Signal-locality, uncertainty, and the subquantum H-theorem. I, II. *Phys. Lett. A* **156**, 5;
  **158**, 1 (1991).
- B. F. Toner, D. Bacon. Communication cost of simulating Bell correlations. *Phys. Rev. Lett.* **91**, 187904 (2003).
- G. C. Ghirardi, A. Rimini, T. Weber. Unified dynamics for microscopic and macroscopic systems.
  *Phys. Rev. D* **34**, 470 (1986).
- P. Pearle. Combining stochastic dynamical state-vector reduction with spontaneous localization.
  *Phys. Rev. A* **39**, 2277 (1989).
- G. C. Ghirardi, P. Pearle, A. Rimini. *Phys. Rev. A* **42**, 78 (1990).
- A. Bassi, K. Lochan, S. Satin, T. P. Singh, H. Ulbricht. Models of wave-function collapse, underlying theories,
  and experimental tests. *Rev. Mod. Phys.* **85**, 471 (2013).
- A. Vinante et al. Improved noninterferometric test of collapse models using ultracold cantilevers.
  *Phys. Rev. Lett.* **119**, 110401 (2017).
- M. Carlesso et al. Present status and future challenges of non-interferometric tests of collapse models.
  *Nat. Phys.* **18**, 243 (2022).
- N. Gisin. Stochastic quantum dynamics and relativity. *Helv. Phys. Acta* **62**, 363 (1989).
- N. Gisin, I. C. Percival. The quantum-state diffusion model applied to open systems. *J. Phys. A* **25**, 5677 (1992).
- J. Dalibard, Y. Castin, K. Mølmer. Wave-function approach to dissipative processes in quantum optics.
  *Phys. Rev. Lett.* **68**, 580 (1992).
- M. B. Plenio, P. L. Knight. The quantum-jump approach to dissipative dynamics in quantum optics.
  *Rev. Mod. Phys.* **70**, 101 (1998).
- S. Weinberg. Testing quantum mechanics. *Ann. Phys.* **194**, 336 (1989); Precision tests of quantum mechanics.
  *Phys. Rev. Lett.* **62**, 485 (1989).
- J. J. Bollinger, D. J. Heinzen, W. M. Itano, S. L. Gilbert, D. J. Wineland. Test of the linearity of quantum
  mechanics by rf spectroscopy of the ⁹Be⁺ ground state. *Phys. Rev. Lett.* **63**, 1031 (1989).
- N. Gisin. Weinberg's non-linear quantum mechanics and supraluminal communications. *Phys. Lett. A* **143**, 1 (1990).
- J. Polchinski. Weinberg's nonlinear quantum mechanics and the Einstein-Podolsky-Rosen paradox.
  *Phys. Rev. Lett.* **66**, 397 (1991).

## Тензорные сети

- G. Vidal. Efficient classical simulation of slightly entangled quantum computations. *Phys. Rev. Lett.* **91**,
  147902 (2003).
- U. Schollwöck. The density-matrix renormalization group in the age of matrix product states.
  *Ann. Phys.* **326**, 96 (2011).
- R. Orús. A practical introduction to tensor networks. *Ann. Phys.* **349**, 117 (2014).
