# QHKC-KH-v1: key-driven HoloCube vs matched filter - exploratory, NOT confirmatory

branch `qhkc-binary-key-experiment`, commit `bef45e8f59c703b4695300959dc262ee1fb89646` (dirty: False); config `configs\qhkc_key_holocube_v1.json` sha256 `dbe2a15950a9fc61`; seeds [5120, 5121, 5122, 5123, 5124]; python 3.13.5, numpy 2.2.6, scipy 1.15.3; runtime 1226 s

keys: L = 256, key_seed 1, <K0,K1> = +0.0469, sha256 dc1c74a9e4a7d98b

## A priori (codebook and keys only, before any data)

| decoder | D | codebook | response | e (codebook-exact) | e(D) formula |
|---|---|---|---|---|---|
| KH | 16384 | random s1 | correlation | 0.9884 | 0.9885 |
| KH_D512_c1 | 512 | random s1 | correlation | 0.7739 | 0.7559 |
| KH_D512_c2 | 512 | random s2 | correlation | 0.7608 | 0.7559 |
| KH_D512_c3 | 512 | random s3 | correlation | 0.7567 | 0.7559 |
| KH_D2048_c1 | 2048 | random s1 | correlation | 0.9236 | 0.9177 |
| KH_D2048_c2 | 2048 | random s2 | correlation | 0.9152 | 0.9177 |
| KH_D2048_c3 | 2048 | random s3 | correlation | 0.9188 | 0.9177 |
| KH_D16384_c1 | 16384 | random s1 | correlation | 0.9884 | 0.9885 |
| KH_D16384_c2 | 16384 | random s2 | correlation | 0.9890 | 0.9885 |
| KH_D16384_c3 | 16384 | random s3 | correlation | 0.9873 | 0.9885 |
| KH_inner_random | 16384 | random s1 | inner | 0.9883 | 0.9885 |
| KH_corr_orthogonal | 16384 | orthogonal s1 | correlation | 1.0000 | 1.0000 |
| KH_inner_orthogonal | 16384 | orthogonal s1 | inner | 1.0000 | 1.0000 |

## A. Audit

leakage audit pair_stream: True; register: True; primary key decoder problems: none; sequential accumulation (observe frame by frame vs fresh prefix decode): {'checkpoints_compared': 10, 'max_abs_difference': 0.0, 'passed': True}; integrity: {'keys_unchanged': True, 'keys_rederived_equal': True, 'decoder_memories_unchanged': True, 'same_data_fingerprint_for_all_decoders': 'each evaluation computes one fingerprint and passes one list of views to every decoder (see per_seed fingerprints)'}

## X. Exact decoder-output laws (standard model)

26 configurations, 6 slots: max bob_law_max_tv = 9.0e-16; max MF_output_law_max_tv = 9.0e-16; max MF_p_symbol1_range = 1.1e-15; max KH_output_law_max_tv = 9.0e-16; max KH_p_symbol1_range = 1.3e-15; max KH_random_decoys_output_law_max_tv = 9.0e-16; max KH_random_decoys_p_symbol1_range = 6.7e-16

## N. Standard quantum model, C1 vs C2 (pooled over 5 seeds)

| configuration | n | AUC MF [95 %] | AUC KH [95 %] | accuracy MF | accuracy KH | Fisher p MF | Fisher p KH |
|---|---|---|---|---|---|---|---|
| pair_stream/phi_plus/projective | [1000, 1000] | 0.516 [0.491, 0.541] | 0.514 [0.489, 0.539] | 0.516 | 0.515 | 0.152 | 0.180 |
| pair_stream/phi_plus/rotation | [1000, 1000] | 0.506 [0.480, 0.531] | 0.502 [0.476, 0.527] | 0.499 | 0.495 | 1.000 | 0.687 |
| pair_stream/phi_plus/flip | [1000, 1000] | 0.501 [0.476, 0.527] | 0.503 [0.478, 0.528] | 0.499 | 0.503 | 1.000 | 0.823 |
| pair_stream/phi_plus/weak | [1000, 1000] | 0.500 [0.474, 0.525] | 0.501 [0.475, 0.526] | 0.509 | 0.501 | 0.421 | 0.964 |
| pair_stream/phi_plus/dephasing | [1000, 1000] | 0.494 [0.469, 0.519] | 0.499 [0.474, 0.524] | 0.496 | 0.499 | 0.788 | 1.000 |
| pair_stream/phi_plus/amplitude_damping | [1000, 1000] | 0.518 [0.493, 0.544] | 0.518 [0.493, 0.543] | 0.504 | 0.508 | 0.720 | 0.474 |
| pair_stream/partial(a0.3)/projective | [1000, 1000] | 0.519 [0.494, 0.544] | 0.518 [0.492, 0.543] | 0.514 | 0.517 | 0.210 | 0.126 |
| register/phi_plus/projective | [500, 500] | 0.513 [0.477, 0.549] | 0.511 [0.475, 0.546] | 0.525 | 0.518 | 0.129 | 0.282 |

F1_physics_auc: 16 tests, alpha 0.01, rejected: none, min p_Holm 1.000

F1_physics_decisions: 18 tests, alpha 0.01, rejected: none, min p_Holm 1.000

F1_physics_marginals: 24 tests, alpha 0.01, rejected: none, min p_Holm 0.726

F2_comparison: 6 tests, alpha 0.05, rejected: none, min p_Holm 0.155

C0 / C1 / C2 decisions (counts symbol 0, symbol 1): MF: [[511, 489], [524, 476], [491, 509]] (chi2 p 0.331); KH: [[504, 496], [516, 484], [485, 515]] (chi2 p 0.376)

## P. Synthetic positive control (pooled over 5 seeds; identical planted data for every decoder)

| eps | decoder | AUC [95 %] | predicted AUC | accuracy [95 %] | predicted accuracy | BER | FPR | FNR | d' | ties |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | MF | 0.5159 [0.491, 0.541] | 0.5000 | 0.5165 [0.495, 0.538] | 0.5000 | 0.4835 | 0.476 | 0.491 | 0.040 | 35 |
| 0.0 | KH | 0.5138 [0.489, 0.539] | 0.5000 | 0.5155 [0.494, 0.537] | 0.5000 | 0.4845 | 0.484 | 0.485 | 0.036 | 0 |
| 0.01 | MF | 0.7485 [0.727, 0.770] | 0.7340 | 0.6935 [0.673, 0.713] | 0.6707 | 0.3065 | 0.300 | 0.313 | 0.940 | 36 |
| 0.01 | KH | 0.7454 [0.724, 0.767] | 0.7316 | 0.6835 [0.663, 0.704] | 0.6688 | 0.3165 | 0.320 | 0.313 | 0.926 | 0 |
| 0.02 | MF | 0.8984 [0.884, 0.912] | 0.8943 | 0.8175 [0.800, 0.834] | 0.8116 | 0.1825 | 0.168 | 0.197 | 1.814 | 24 |
| 0.02 | KH | 0.8962 [0.882, 0.910] | 0.8916 | 0.8155 [0.798, 0.832] | 0.8088 | 0.1845 | 0.179 | 0.190 | 1.792 | 0 |
| 0.05 | MF | 0.9994 [0.998, 1.000] | 0.9991 | 0.9890 [0.983, 0.993] | 0.9864 | 0.0110 | 0.009 | 0.013 | 4.540 | 5 |
| 0.05 | KH | 0.9993 [0.998, 1.000] | 0.9990 | 0.9890 [0.983, 0.993] | 0.9855 | 0.0110 | 0.009 | 0.013 | 4.493 | 0 |

### Paired comparison KH (primary) - MF

| eps | Delta AUC | DeLong 95 % | bootstrap 95 % | DeLong p | TOST +-0.01 | Delta accuracy | McNemar (KH only / MF only) | McNemar p | agreement | score corr |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | -0.0020 | [-0.006, 0.002] | [-0.006, 0.002] | 0.349 | True | -0.0010 | 57 / 59 | 0.926 | 0.9420 | 0.9872 |
| 0.01 | -0.0031 | [-0.007, 0.001] | [-0.007, 0.001] | 0.0932 | True | -0.0100 | 34 / 54 | 0.0422 | 0.9560 | 0.9894 |
| 0.02 | -0.0022 | [-0.004, 0.000] | [-0.004, -0.000] | 0.0582 | True | -0.0020 | 32 / 36 | 0.716 | 0.9660 | 0.9929 |
| 0.05 | -0.0002 | [-0.000, -0.000] | [-0.000, -0.000] | 0.0259 | True | +0.0000 | 1 / 1 | 1 | 0.9990 | 0.9977 |

F2_comparison (Holm, alpha 0.05): rejected none; rows: eps0.01/delta_auc_delong p 0.0932 / p_Holm 0.28; eps0.01/accuracy_mcnemar p 0.0422 / p_Holm 0.211; eps0.02/delta_auc_delong p 0.0582 / p_Holm 0.233; eps0.02/accuracy_mcnemar p 0.716 / p_Holm 1; eps0.05/delta_auc_delong p 0.0259 / p_Holm 0.155; eps0.05/accuracy_mcnemar p 1 / p_Holm 1

### Sweep and diagnostics (Delta AUC vs MF, DeLong 95 %)

| decoder | e a priori | eps 0.0 | eps 0.01 | eps 0.02 | eps 0.05 | max abs(Delta S - Delta S_MF) at eps 0.05 | agreement with MF at eps 0.05 |
|---|---|---|---|---|---|---|---|
| KH_D512_c1 | 0.7739 | -0.0009 [-0.018, 0.017] | -0.0483 [-0.063, -0.033] | -0.0554 [-0.067, -0.044] | -0.0057 [-0.008, -0.004] | 2.21e-01 | 0.9695 |
| KH_D512_c2 | 0.7608 | -0.0096 [-0.028, 0.008] | -0.0569 [-0.073, -0.041] | -0.0654 [-0.078, -0.053] | -0.0071 [-0.009, -0.005] | 2.08e-01 | 0.9595 |
| KH_D512_c3 | 0.7567 | -0.0090 [-0.028, 0.010] | -0.0516 [-0.069, -0.034] | -0.0567 [-0.069, -0.044] | -0.0059 [-0.008, -0.004] | 2.50e-01 | 0.9640 |
| KH_D2048_c1 | 0.9236 | -0.0073 [-0.017, 0.003] | -0.0241 [-0.033, -0.015] | -0.0212 [-0.028, -0.015] | -0.0006 [-0.001, -0.000] | 1.75e-01 | 0.9890 |
| KH_D2048_c2 | 0.9152 | -0.0069 [-0.018, 0.004] | -0.0215 [-0.031, -0.012] | -0.0200 [-0.027, -0.013] | -0.0012 [-0.002, -0.001] | 1.90e-01 | 0.9825 |
| KH_D2048_c3 | 0.9188 | -0.0010 [-0.012, 0.010] | -0.0190 [-0.028, -0.010] | -0.0180 [-0.025, -0.011] | -0.0006 [-0.001, -0.000] | 1.82e-01 | 0.9870 |
| KH_D16384_c1 | 0.9884 | -0.0020 [-0.006, 0.002] | -0.0031 [-0.007, 0.001] | -0.0022 [-0.004, 0.000] | -0.0002 [-0.000, -0.000] | 1.54e-01 | 0.9990 |
| KH_D16384_c2 | 0.9890 | -0.0023 [-0.006, 0.002] | -0.0025 [-0.006, 0.001] | -0.0022 [-0.004, 0.000] | -0.0001 [-0.000, 0.000] | 1.60e-01 | 0.9965 |
| KH_D16384_c3 | 0.9873 | +0.0009 [-0.004, 0.005] | -0.0016 [-0.005, 0.002] | -0.0027 [-0.005, -0.000] | -0.0001 [-0.000, 0.000] | 1.58e-01 | 0.9950 |
| KH_inner_random | 0.9883 | -0.0019 [-0.006, 0.002] | -0.0029 [-0.006, 0.001] | -0.0022 [-0.004, 0.000] | -0.0002 [-0.000, -0.000] | 1.18e-02 | 0.9990 |
| KH_corr_orthogonal | 1.0000 | +0.0000 [-0.000, 0.001] | -0.0000 [-0.000, 0.000] | -0.0002 [-0.000, 0.000] | +0.0000 [-0.000, 0.000] | 1.46e-01 | 0.9975 |
| KH_inner_orthogonal | 1.0000 | +0.0004 [-0.000, 0.001] | +0.0004 [0.000, 0.001] | +0.0002 [-0.000, 0.000] | +0.0000 [-0.000, 0.000] | 4.02e-16 | 0.9975 |

### Per-seed AUC (MF / KH)

| seed | eps 0.0 | eps 0.01 | eps 0.02 | eps 0.05 |
|---|---|---|---|---|
| 5120 | 0.564 / 0.573 | 0.782 / 0.785 | 0.916 / 0.915 | 0.999 / 0.999 |
| 5121 | 0.499 / 0.491 | 0.737 / 0.732 | 0.894 / 0.890 | 1.000 / 1.000 |
| 5122 | 0.521 / 0.522 | 0.752 / 0.750 | 0.897 / 0.895 | 0.999 / 0.999 |
| 5123 | 0.515 / 0.502 | 0.746 / 0.733 | 0.892 / 0.884 | 0.999 / 0.999 |
| 5124 | 0.478 / 0.480 | 0.723 / 0.723 | 0.892 / 0.894 | 1.000 / 0.999 |

## S. Sequential decoding

### Checkpoints (accumulated history; accuracy MF / KH; AUC MF / KH; mean Delta S class 0 / 1 KH)

| eps | frames | n | accuracy MF | accuracy KH | AUC MF | AUC KH | Delta S KH (class 0 / 1) | McNemar p |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 1 | 256 | 0.514 | 0.513 | 0.515 | 0.513 | -0.0029 / -0.0010 | 0.927 |
| 0.0 | 2 | 512 | 0.490 | 0.496 | 0.500 | 0.500 | -0.0015 / -0.0014 | 0.278 |
| 0.0 | 4 | 1024 | 0.505 | 0.505 | 0.500 | 0.502 | -0.0014 / -0.0014 | 1 |
| 0.0 | 8 | 2048 | 0.513 | 0.507 | 0.516 | 0.517 | -0.0022 / +0.0003 | 0.311 |
| 0.0 | 16 | 4096 | 0.516 | 0.515 | 0.516 | 0.514 | -0.0013 / +0.0005 | 0.926 |
| 0.01 | 1 | 256 | 0.558 | 0.552 | 0.575 | 0.573 | -0.0081 / +0.0043 | 0.267 |
| 0.01 | 2 | 512 | 0.551 | 0.553 | 0.584 | 0.583 | -0.0090 / +0.0061 | 0.755 |
| 0.01 | 4 | 1024 | 0.590 | 0.598 | 0.624 | 0.626 | -0.0121 / +0.0091 | 0.176 |
| 0.01 | 8 | 2048 | 0.647 | 0.648 | 0.688 | 0.688 | -0.0176 / +0.0154 | 0.917 |
| 0.01 | 16 | 4096 | 0.694 | 0.683 | 0.748 | 0.745 | -0.0232 / +0.0219 | 0.0422 |
| 0.02 | 1 | 256 | 0.600 | 0.598 | 0.635 | 0.632 | -0.0137 / +0.0096 | 0.704 |
| 0.02 | 2 | 512 | 0.617 | 0.609 | 0.669 | 0.666 | -0.0170 / +0.0136 | 0.155 |
| 0.02 | 4 | 1024 | 0.674 | 0.676 | 0.737 | 0.738 | -0.0234 / +0.0199 | 0.749 |
| 0.02 | 8 | 2048 | 0.750 | 0.750 | 0.822 | 0.822 | -0.0331 / +0.0300 | 1 |
| 0.02 | 16 | 4096 | 0.818 | 0.816 | 0.898 | 0.896 | -0.0450 / +0.0429 | 0.716 |
| 0.05 | 1 | 256 | 0.728 | 0.716 | 0.796 | 0.792 | -0.0302 / +0.0258 | 0.016 |
| 0.05 | 2 | 512 | 0.780 | 0.779 | 0.866 | 0.862 | -0.0393 / +0.0373 | 0.909 |
| 0.05 | 4 | 1024 | 0.872 | 0.874 | 0.946 | 0.944 | -0.0552 / +0.0528 | 0.665 |
| 0.05 | 8 | 2048 | 0.950 | 0.949 | 0.989 | 0.988 | -0.0794 / +0.0768 | 0.648 |
| 0.05 | 16 | 4096 | 0.989 | 0.989 | 0.999 | 0.999 | -0.1096 / +0.1080 | 1 |

### Per-frame decoding (C3 / C5)

| scenario / eps | frames | BER MF [95 %] | BER KH | ties MF / KH | McNemar p | agreement |
|---|---|---|---|---|---|---|
| C3/0.0 | 8000 | 0.5052 [0.494, 0.516] | 0.5031 | 613 / 0 | 0.451 | 0.9436 |
| C3/0.02 | 8000 | 0.4125 [0.402, 0.423] | 0.4134 | 556 / 0 | 0.771 | 0.9471 |
| C3/0.05 | 8000 | 0.2885 [0.279, 0.299] | 0.2886 | 504 / 0 | 1 | 0.9481 |
| C5/0.0 | 8000 | 0.5002 [0.489, 0.511] | 0.4991 | 572 / 0 | 0.688 | 0.9504 |
| C5/0.02 | 8000 | 0.4111 [0.400, 0.422] | 0.4075 | 563 / 0 | 0.176 | 0.9464 |
| C5/0.05 | 8000 | 0.2854 [0.276, 0.295] | 0.2875 | 501 / 0 | 0.401 | 0.9546 |

## K. Key controls (pooled)

### eps = 0.0

| control | AUC MF | AUC KH |
|---|---|---|
| correct | 0.5159 | 0.5138 |
| swapped | 0.4841 | 0.4862 |
| orthogonal_decoys | 0.5037 | 0.5025 |
| random_decoys | 0.5337 | 0.5325 |
| within_frame_shuffle | 0.4988 | 0.4972 |

random key pairs (20): AUC MF mean 0.5032 (SD 0.012517533612896748), KH mean 0.5035 (SD 0.012617563664653284); corr(predicted cross-talk AUC, observed): {'MF': None, 'KH': None}; decoy predicted MF AUC {'random_decoys': 0.5, 'orthogonal_decoys': 0.5}; swapped keys give exactly -Delta S: {'MF': True, 'KH': True}

### eps = 0.05

| control | AUC MF | AUC KH |
|---|---|---|
| correct | 0.9994 | 0.9993 |
| swapped | 0.0006 | 0.0007 |
| orthogonal_decoys | 0.5004 | 0.4892 |
| random_decoys | 0.4132 | 0.4148 |
| within_frame_shuffle | 0.5068 | 0.5029 |

random key pairs (20): AUC MF mean 0.5128 (SD 0.0957113771720499), KH mean 0.5117 (SD 0.09026408417659523); corr(predicted cross-talk AUC, observed): {'MF': 0.9900487381578216, 'KH': 0.9707969280003067}; decoy predicted MF AUC {'random_decoys': 0.3735406387660055, 'orthogonal_decoys': 0.5}; swapped keys give exactly -Delta S: {'MF': True, 'KH': True}

