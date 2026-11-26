# QHKC exploratory run (seed 5101) - NOT confirmatory

keys: L = 256, key_seed 1, <K0,K1>/L = +0.0469, sha256 dc1c74a9e4a7d98b; runtime 524 s

## X. Exact no-signalling (standard model)

108 configurations (6 families x 3 sources x 3 models x 2 orders, 6 slots, all histories, programs C0 / K0 / K1 / all-chip+ / all-chip-): max TV(Bob's law) = 9.0e-16; min TV(joint law, chip+ vs chip-) = 0.117; max |rho_B shift| = 2.3e-16

## L. Leakage audit

| configuration | passed | Bob's outcomes C0/C1/C2 identical (bob_first, same streams) |
|---|---|---|
| pair_stream/projective | True | True |
| pair_stream/rotation | True | True |
| pair_stream/flip | True | True |
| pair_stream/weak | True | True |
| pair_stream/dephasing | True | True |
| pair_stream/amplitude_damping | True | True |
| register/projective | True | True |

## E1. C1_vs_C2: AUC of Bob-local decoders (standard model)

| configuration | mf_delta | mf_energy | mf_presence | marginal_mean | mf_delta[X] | mf_delta[Y] | mf_delta[Z] | logistic | holocube |
|---|---|---|---|---|---|---|---|---|---|
| pair_stream/phi_plus/projective | 0.489 | 0.499 | 0.478 | 0.510 | 0.496 | 0.507 | 0.477 | 0.497 | 0.484 |
| pair_stream/phi_plus/rotation | 0.495 | 0.481 | 0.543 | 0.499 | 0.483 | 0.508 | 0.493 | 0.518 | 0.491 |
| pair_stream/phi_plus/flip | 0.536 | 0.516 | 0.490 | 0.553 | 0.531 | 0.494 | 0.539 | 0.514 | 0.547 |
| pair_stream/phi_plus/weak | 0.497 | 0.487 | 0.457 | 0.494 | 0.509 | 0.487 | 0.472 | 0.540 | 0.468 |
| pair_stream/phi_plus/dephasing | 0.497 | 0.527 | 0.486 | 0.476 | 0.465 | 0.525 | 0.502 | 0.492 | 0.520 |
| pair_stream/phi_plus/amplitude_damping | 0.521 | 0.483 | 0.471 | 0.488 | 0.497 | 0.519 | 0.493 | 0.548 | 0.466 |
| pair_stream/partial(a0.3)/projective | 0.477 | 0.512 | 0.499 | 0.472 | 0.519 | 0.485 | 0.454 | 0.486 | 0.531 |
| pair_stream/partial(a0.3)/rotation | 0.470 | 0.490 | 0.459 | 0.491 | 0.531 | 0.456 | 0.457 | 0.469 | 0.493 |
| pair_stream/partial(a0.3)/amplitude_damping | 0.511 | 0.497 | 0.494 | 0.487 | 0.503 | 0.487 | 0.533 | 0.518 | 0.487 |
| pair_stream/phi_plus(w0.3)/projective | 0.535 | 0.469 | 0.448 | 0.485 | 0.536 | 0.550 | 0.493 | 0.492 | 0.529 |
| pair_stream/phi_plus(w0.3)/rotation | 0.524 | 0.541 | 0.513 | 0.539 | 0.499 | 0.540 | 0.508 | 0.484 | 0.506 |
| pair_stream/phi_plus(w0.3)/amplitude_damping | 0.489 | 0.534 | 0.480 | 0.498 | 0.501 | 0.475 | 0.515 | 0.478 | 0.541 |
| register/phi_plus/projective | 0.444 | 0.527 | 0.542 | 0.413 | 0.448 | 0.479 | 0.453 | 0.578 | 0.426 |
| register/phi_plus/rotation | 0.520 | 0.421 | 0.486 | 0.475 | 0.500 | 0.508 | 0.537 | 0.551 | 0.477 |
| register/phi_plus/weak | 0.491 | 0.419 | 0.492 | 0.476 | 0.506 | 0.503 | 0.506 | 0.505 | 0.442 |
| register/phi_plus/amplitude_damping | 0.574 | 0.474 | 0.519 | 0.528 | 0.519 | 0.543 | 0.564 | 0.526 | 0.460 |

## E1. C0_vs_active: AUC of Bob-local decoders (standard model)

| configuration | mf_delta | mf_energy | mf_presence | marginal_mean | mf_delta[X] | mf_delta[Y] | mf_delta[Z] | logistic | holocube |
|---|---|---|---|---|---|---|---|---|---|
| pair_stream/phi_plus/projective | 0.522 | 0.455 | 0.539 | 0.493 | 0.503 | 0.513 | 0.513 | 0.541 | 0.467 |
| pair_stream/phi_plus/rotation | 0.531 | 0.474 | 0.520 | 0.484 | 0.484 | 0.548 | 0.514 | 0.527 | 0.513 |
| pair_stream/phi_plus/flip | 0.554 | 0.497 | 0.491 | 0.498 | 0.540 | 0.522 | 0.534 | 0.500 | 0.445 |
| pair_stream/phi_plus/weak | 0.476 | 0.504 | 0.443 | 0.537 | 0.501 | 0.440 | 0.523 | 0.463 | 0.505 |
| pair_stream/phi_plus/dephasing | 0.449 | 0.408 | 0.510 | 0.516 | 0.494 | 0.482 | 0.449 | 0.528 | 0.505 |
| pair_stream/phi_plus/amplitude_damping | 0.504 | 0.443 | 0.469 | 0.506 | 0.453 | 0.513 | 0.530 | 0.466 | 0.496 |
| pair_stream/partial(a0.3)/projective | 0.480 | 0.533 | 0.550 | 0.455 | 0.491 | 0.473 | 0.466 | 0.526 | 0.458 |
| pair_stream/partial(a0.3)/rotation | 0.472 | 0.499 | 0.523 | 0.507 | 0.502 | 0.464 | 0.492 | 0.514 | 0.490 |
| pair_stream/partial(a0.3)/amplitude_damping | 0.505 | 0.552 | 0.516 | 0.486 | 0.485 | 0.514 | 0.503 | 0.507 | 0.506 |
| pair_stream/phi_plus(w0.3)/projective | 0.556 | 0.497 | 0.519 | 0.495 | 0.534 | 0.547 | 0.530 | 0.499 | 0.449 |
| pair_stream/phi_plus(w0.3)/rotation | 0.501 | 0.505 | 0.500 | 0.521 | 0.500 | 0.484 | 0.511 | 0.490 | 0.513 |
| pair_stream/phi_plus(w0.3)/amplitude_damping | 0.512 | 0.498 | 0.420 | 0.542 | 0.459 | 0.475 | 0.555 | 0.493 | 0.490 |
| register/phi_plus/projective | 0.489 | 0.493 | 0.444 | 0.562 | 0.532 | 0.445 | 0.487 | 0.547 | 0.392 |
| register/phi_plus/rotation | 0.497 | 0.523 | 0.469 | 0.487 | 0.493 | 0.548 | 0.456 | 0.479 | 0.544 |
| register/phi_plus/weak | 0.487 | 0.516 | 0.496 | 0.478 | 0.445 | 0.523 | 0.503 | 0.521 | 0.425 |
| register/phi_plus/amplitude_damping | 0.538 | 0.527 | 0.453 | 0.520 | 0.577 | 0.527 | 0.499 | 0.463 | 0.502 |

Holm over 288 physical tests: rejected at 0.01: none; min p_Holm 0.409; max |AUC - 0.5| 0.108; TOST |AUC - 0.5| < 0.1: 248 / 288

## P. SYNTHETIC positive control (planted signal; not physics)

| eps | mf_delta | logistic | holocube |
|---|---|---|---|
| 0.01 | 0.727 | 0.710 | 0.527 |
| 0.02 | 0.886 | 0.879 | 0.633 |
| 0.05 | 0.999 | 0.999 | 0.953 |

## N. Negative controls (on the planted eps = 0.05 data, AUC there 0.999)

decoy keys 0.493; within-frame shuffle 0.433; label permutation 0.503; cyclic basis schedule (physics) mf_delta 0.479; corr(Alice stream, Bob stream) -0.0052

## S. Checker sensitivity (operation on BOB's qubit - not available to Alice)

exact TV(Bob's law) = 0.110; mf_delta[Z] AUC 0.000; mf_delta AUC 0.014; logistic 1.000

## J. Two-party oracle (Alice's outcomes = classical channel)

AUC 1.000; accuracy 1.000

## E3. Sequences

| scenario | bit error | 95 % CI | p vs 0.5 | transition F1 | F1 permutation null |
|---|---|---|---|---|---|
| C3/pair_stream/projective | 0.510 | [0.486, 0.534] | 0.438 | 0.474 | 0.445 |
| C3/pair_stream/projective/POSITIVE_eps0.02 | 0.427 | [0.403, 0.451] | 5.38e-09 | 0.479 | 0.443 |
| C3/pair_stream/projective/POSITIVE_eps0.05 | 0.302 | [0.280, 0.325] | 6.38e-58 | 0.540 | 0.460 |
| C3/register/projective | 0.515 | [0.466, 0.564] | 0.582 | 0.427 | 0.432 |
| C5/pair_stream/projective | 0.490 | [0.466, 0.514] | 0.438 | 0.496 | 0.471 |
| C5/pair_stream/projective/POSITIVE_eps0.02 | 0.406 | [0.382, 0.430] | 4.45e-14 | 0.511 | 0.468 |
| C5/pair_stream/projective/POSITIVE_eps0.05 | 0.296 | [0.274, 0.318] | 1.24e-61 | 0.594 | 0.474 |
| C5/register/projective | 0.490 | [0.441, 0.539] | 0.726 | 0.458 | 0.460 |

## E4. Onset / offset (CUSUM, threshold from C0 at false alarm 0.05)

threshold 7.112; false alarm on fresh C0 0.060

| duration (frames) | data | detected | median delay (slots) | median onset error | median offset error |
|---|---|---|---|---|---|
| 4 | physics | 0.020 | 1343.0 | 28.5 | 657.5 |
| 4 | POSITIVE_eps0.05 | 0.150 | 935.0 | -4.0 | 47.0 |
| 4 | POSITIVE_eps0.1 | 0.600 | 779.5 | -84.0 | 51.5 |
| 8 | physics | 0.020 | 2316.0 | 1472.5 | 355.5 |
| 8 | POSITIVE_eps0.05 | 0.330 | 1437.0 | 0.0 | -204.0 |
| 8 | POSITIVE_eps0.1 | 0.920 | 932.5 | 7.0 | 10.5 |
| 16 | physics | 0.040 | 1765.5 | 1161.0 | -1668.0 |
| 16 | POSITIVE_eps0.05 | 0.570 | 2366.0 | 267.0 | -649.0 |
| 16 | POSITIVE_eps0.1 | 1.000 | 966.5 | -7.0 | 58.0 |
