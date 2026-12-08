# Paper 9 v2 — Master Statistical Audit

## Cell Counts

- `phase1_smoke`: **14**
- `phase2_dual_protocol`: **300**
- `phase3_cross_arch`: **220**
- `phase4_noise_ood`: **280**
- `phase5_efficiency`: **8**

## Phase 2: Dual Protocol (Common Recipe vs Per-Arm Tuned)

| Dataset | SNR | Arm | Protocol A (50 ep) | Protocol B (150 ep tuned) | Δ(B-A) [95% CI] | p |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| ottawa_disjoint | +0 dB | `bm3` | 99.92±0.07 | 99.97±0.06 | +0.05 [-0.04, +0.14] | 0.1778 |
| ottawa_disjoint | +0 dB | `bm3_frozen_all` | 99.87±0.13 | 99.97±0.06 | +0.11 [-0.03, +0.25] | 0.0993 |
| ottawa_disjoint | +0 dB | `bm3_frozen_nogate` | 87.07±3.17 | 99.25±0.46 | +12.19 [+8.45, +15.92] | 0.0008 |
| ottawa_disjoint | +0 dB | `bm3_frozen_add` | 87.97±3.23 | 99.39±0.51 | +11.41 [+7.27, +15.56] | 0.0016 |
| ottawa_disjoint | +0 dB | `s4d` | 83.92±6.02 | 98.29±1.25 | +14.37 [+5.64, +23.10] | 0.0103 |
| ottawa_disjoint | -6 dB | `bm3` | 95.34±0.67 | 96.16±1.17 | +0.82 [+0.10, +1.55] | 0.0348 |
| ottawa_disjoint | -6 dB | `bm3_frozen_all` | 93.78±0.90 | 94.96±0.79 | +1.18 [+0.34, +2.02] | 0.0178 |
| ottawa_disjoint | -6 dB | `bm3_frozen_nogate` | 61.68±10.08 | 72.32±2.79 | +10.64 [-0.02, +21.29] | 0.0502 |
| ottawa_disjoint | -6 dB | `bm3_frozen_add` | 62.99±9.21 | 71.65±3.32 | +8.66 [-2.73, +20.06] | 0.1024 |
| ottawa_disjoint | -6 dB | `s4d` | 42.96±5.71 | 90.10±3.54 | +47.14 [+36.23, +58.04] | 0.0003 |
| seu_cross_speed | +0 dB | `bm3` | 63.43±5.50 | 65.08±4.77 | +1.66 [-0.23, +3.55] | 0.0714 |
| seu_cross_speed | +0 dB | `bm3_frozen_all` | 59.94±6.54 | 53.69±3.05 | -6.24 [-10.92, -1.57] | 0.0207 |
| seu_cross_speed | +0 dB | `bm3_frozen_nogate` | 23.94±13.49 | 40.79±15.75 | +16.85 [+10.92, +22.79] | 0.0014 |
| seu_cross_speed | +0 dB | `bm3_frozen_add` | 27.52±18.85 | 46.25±16.68 | +18.73 [+9.50, +27.96] | 0.0049 |
| seu_cross_speed | +0 dB | `s4d` | 53.41±4.90 | 67.61±2.49 | +14.20 [+8.34, +20.07] | 0.0025 |
| seu_cross_speed | -6 dB | `bm3` | 56.41±4.60 | 55.86±3.34 | -0.54 [-3.02, +1.94] | 0.5761 |
| seu_cross_speed | -6 dB | `bm3_frozen_all` | 50.51±1.45 | 47.01±2.33 | -3.49 [-7.03, +0.04] | 0.0518 |
| seu_cross_speed | -6 dB | `bm3_frozen_nogate` | 15.63±7.83 | 25.64±12.21 | +10.01 [+4.29, +15.73] | 0.0083 |
| seu_cross_speed | -6 dB | `bm3_frozen_add` | 21.63±14.14 | 38.67±17.54 | +17.04 [+3.95, +30.12] | 0.0225 |
| seu_cross_speed | -6 dB | `s4d` | 37.44±3.94 | 55.65±3.65 | +18.22 [+9.49, +26.94] | 0.0044 |
| xjtu_fwd | +0 dB | `bm3` | 88.29±3.83 | 91.20±1.38 | +2.91 [-2.40, +8.22] | 0.2030 |
| xjtu_fwd | +0 dB | `bm3_frozen_all` | 89.46±1.76 | 89.87±1.99 | +0.41 [-3.52, +4.34] | 0.7871 |
| xjtu_fwd | +0 dB | `bm3_frozen_nogate` | 84.13±6.08 | 93.41±1.36 | +9.29 [+3.30, +15.28] | 0.0126 |
| xjtu_fwd | +0 dB | `bm3_frozen_add` | 84.10±5.87 | 93.27±1.38 | +9.17 [+3.36, +14.97] | 0.0118 |
| xjtu_fwd | +0 dB | `s4d` | 68.30±3.91 | 67.14±2.67 | -1.15 [-3.96, +1.65] | 0.3175 |
| xjtu_fwd | -6 dB | `bm3` | 85.14±1.32 | 82.62±3.96 | -2.52 [-6.64, +1.60] | 0.1647 |
| xjtu_fwd | -6 dB | `bm3_frozen_all` | 88.55±1.43 | 86.15±0.76 | -2.40 [-4.87, +0.07] | 0.0543 |
| xjtu_fwd | -6 dB | `bm3_frozen_nogate` | 56.17±3.36 | 90.28±1.23 | +34.11 [+30.82, +37.40] | 0.0000 |
| xjtu_fwd | -6 dB | `bm3_frozen_add` | 65.30±12.67 | 89.90±1.65 | +24.61 [+8.30, +40.91] | 0.0138 |
| xjtu_fwd | -6 dB | `s4d` | 68.54±2.51 | 84.36±5.23 | +15.82 [+8.06, +23.58] | 0.0048 |

## Phase 3: Cross-Architecture Attribution (Per-Arm Tuned, 150 ep)

| Dataset | SNR | Contrast | Δ (pp) | 95% CI | p |
| :--- | :---: | :--- | :---: | :---: | :---: |
| ottawa_disjoint | +0.0dB | `m1_add_minus_frozen` | +0.00 | [+0.00, +0.00] | 1.0000 |
| ottawa_disjoint | +0.0dB | `m1_frozen_minus_full` | +0.00 | [+0.00, +0.00] | 1.0000 |
| ottawa_disjoint | +0.0dB | `m1_nogate_minus_frozen` | -0.03 | [-0.10, +0.05] | 0.3739 |
| ottawa_disjoint | +0.0dB | `m2_add_minus_frozen` | +0.00 | [+0.00, +0.00] | 1.0000 |
| ottawa_disjoint | +0.0dB | `m2_frozen_minus_full` | +0.00 | [+0.00, +0.00] | 1.0000 |
| ottawa_disjoint | +0.0dB | `m2_nogate_minus_frozen` | +0.00 | [+0.00, +0.00] | 1.0000 |
| ottawa_disjoint | +0.0dB | `m3_add_minus_frozen` | -0.59 | [-1.21, +0.04] | 0.0599 |
| ottawa_disjoint | +0.0dB | `m3_frozen_minus_full` | +0.00 | [-0.12, +0.12] | 1.0000 |
| ottawa_disjoint | +0.0dB | `m3_nogate_minus_frozen` | -0.72 | [-1.32, -0.12] | 0.0296 |
| ottawa_disjoint | +0.0dB | `tcn_add_minus_glu` | +0.00 | [+0.00, +0.00] | 1.0000 |
| ottawa_disjoint | +0.0dB | `tcn_nogate_minus_glu` | +0.00 | [+0.00, +0.00] | 1.0000 |
| ottawa_disjoint | -6.0dB | `m1_add_minus_frozen` | +0.11 | [-0.61, +0.82] | 0.7010 |
| ottawa_disjoint | -6.0dB | `m1_frozen_minus_full` | +0.32 | [-0.18, +0.83] | 0.1529 |
| ottawa_disjoint | -6.0dB | `m1_nogate_minus_frozen` | +0.21 | [-0.63, +1.06] | 0.5232 |
| ottawa_disjoint | -6.0dB | `m2_add_minus_frozen` | +0.19 | [-0.81, +1.18] | 0.6288 |
| ottawa_disjoint | -6.0dB | `m2_frozen_minus_full` | +0.88 | [-0.06, +1.82] | 0.0595 |
| ottawa_disjoint | -6.0dB | `m2_nogate_minus_frozen` | +0.13 | [-0.79, +1.06] | 0.7090 |
| ottawa_disjoint | -6.0dB | `m3_add_minus_frozen` | -23.31 | [-27.54, -19.07] | 0.0001 |
| ottawa_disjoint | -6.0dB | `m3_frozen_minus_full` | -1.20 | [-3.58, +1.17] | 0.2326 |
| ottawa_disjoint | -6.0dB | `m3_nogate_minus_frozen` | -22.64 | [-26.61, -18.68] | 0.0001 |
| ottawa_disjoint | -6.0dB | `tcn_add_minus_glu` | +0.05 | [-0.38, +0.49] | 0.7485 |
| ottawa_disjoint | -6.0dB | `tcn_nogate_minus_glu` | -0.45 | [-0.97, +0.06] | 0.0719 |
| xjtu_fwd | +0.0dB | `m1_add_minus_frozen` | -4.27 | [-8.47, -0.07] | 0.0478 |
| xjtu_fwd | +0.0dB | `m1_frozen_minus_full` | -4.30 | [-11.69, +3.09] | 0.1817 |
| xjtu_fwd | +0.0dB | `m1_nogate_minus_frozen` | -4.10 | [-8.89, +0.68] | 0.0758 |
| xjtu_fwd | +0.0dB | `m2_add_minus_frozen` | -1.79 | [-8.12, +4.54] | 0.4766 |
| xjtu_fwd | +0.0dB | `m2_frozen_minus_full` | +14.97 | [+11.25, +18.69] | 0.0004 |
| xjtu_fwd | +0.0dB | `m2_nogate_minus_frozen` | -0.76 | [-6.59, +5.08] | 0.7368 |
| xjtu_fwd | +0.0dB | `m3_add_minus_frozen` | +3.40 | [+0.92, +5.88] | 0.0190 |
| xjtu_fwd | +0.0dB | `m3_frozen_minus_full` | -1.34 | [-4.98, +2.31] | 0.3667 |
| xjtu_fwd | +0.0dB | `m3_nogate_minus_frozen` | +3.55 | [+1.18, +5.91] | 0.0141 |
| xjtu_fwd | +0.0dB | `tcn_add_minus_glu` | -1.82 | [-4.21, +0.58] | 0.1028 |
| xjtu_fwd | +0.0dB | `tcn_nogate_minus_glu` | -1.08 | [-3.47, +1.32] | 0.2796 |
| xjtu_fwd | -6.0dB | `m1_add_minus_frozen` | +5.52 | [+3.05, +7.98] | 0.0034 |
| xjtu_fwd | -6.0dB | `m1_frozen_minus_full` | -7.82 | [-12.62, -3.01] | 0.0107 |
| xjtu_fwd | -6.0dB | `m1_nogate_minus_frozen` | +6.78 | [+1.99, +11.58] | 0.0171 |
| xjtu_fwd | -6.0dB | `m2_add_minus_frozen` | +5.84 | [+2.53, +9.14] | 0.0080 |
| xjtu_fwd | -6.0dB | `m2_frozen_minus_full` | +3.72 | [-1.24, +8.67] | 0.1057 |
| xjtu_fwd | -6.0dB | `m2_nogate_minus_frozen` | +5.43 | [-0.18, +11.05] | 0.0549 |
| xjtu_fwd | -6.0dB | `m3_add_minus_frozen` | +3.75 | [+1.66, +5.84] | 0.0076 |
| xjtu_fwd | -6.0dB | `m3_frozen_minus_full` | +3.53 | [-1.49, +8.55] | 0.1223 |
| xjtu_fwd | -6.0dB | `m3_nogate_minus_frozen` | +4.13 | [+2.02, +6.24] | 0.0056 |
| xjtu_fwd | -6.0dB | `tcn_add_minus_glu` | +7.86 | [+6.66, +9.06] | 0.0001 |
| xjtu_fwd | -6.0dB | `tcn_nogate_minus_glu` | +9.74 | [+7.83, +11.66] | 0.0001 |

## Phase 4: 4-Regime OOD Noise Matrix

| Dataset | Regime | Arm | Mean ± SD | 95% CI |
| :--- | :--- | :--- | :---: | :---: |
| ottawa_disjoint | `awgn(0.0)->awgn(-6.0)` | `bm3` | 49.83±17.53 | [28.06, 71.60] |
| ottawa_disjoint | `awgn(0.0)->awgn(-6.0)` | `bm3_frozen_all` | 20.67±6.43 | [12.68, 28.66] |
| ottawa_disjoint | `awgn(0.0)->awgn(-6.0)` | `bm3_frozen_nogate` | 17.93±2.83 | [14.42, 21.44] |
| ottawa_disjoint | `awgn(0.0)->awgn(-6.0)` | `mamba2` | 61.59±15.90 | [41.85, 81.33] |
| ottawa_disjoint | `awgn(0.0)->awgn(-6.0)` | `mamba2_frozen` | 86.16±8.21 | [75.97, 96.36] |
| ottawa_disjoint | `awgn(0.0)->awgn(-6.0)` | `s4d` | 41.51±6.72 | [33.17, 49.85] |
| ottawa_disjoint | `awgn(0.0)->awgn(-6.0)` | `tcn_glu` | 24.63±8.78 | [13.73, 35.52] |
| ottawa_disjoint | `awgn(0.0)->pink_impulsive(-4.0)` | `bm3` | 52.15±1.49 | [50.31, 54.00] |
| ottawa_disjoint | `awgn(0.0)->pink_impulsive(-4.0)` | `bm3_frozen_all` | 50.41±5.30 | [43.83, 56.98] |
| ottawa_disjoint | `awgn(0.0)->pink_impulsive(-4.0)` | `bm3_frozen_nogate` | 36.94±8.10 | [26.89, 47.00] |
| ottawa_disjoint | `awgn(0.0)->pink_impulsive(-4.0)` | `mamba2` | 54.37±0.51 | [53.74, 55.00] |
| ottawa_disjoint | `awgn(0.0)->pink_impulsive(-4.0)` | `mamba2_frozen` | 53.25±1.02 | [51.98, 54.52] |
| ottawa_disjoint | `awgn(0.0)->pink_impulsive(-4.0)` | `s4d` | 45.77±2.56 | [42.59, 48.95] |
| ottawa_disjoint | `awgn(0.0)->pink_impulsive(-4.0)` | `tcn_glu` | 53.00±0.15 | [52.82, 53.19] |
| ottawa_disjoint | `awgn(None)->awgn(-8.0)` | `bm3` | 57.74±15.94 | [37.95, 77.53] |
| ottawa_disjoint | `awgn(None)->awgn(-8.0)` | `bm3_frozen_all` | 60.13±10.31 | [47.33, 72.93] |
| ottawa_disjoint | `awgn(None)->awgn(-8.0)` | `bm3_frozen_nogate` | 40.41±11.82 | [25.74, 55.09] |
| ottawa_disjoint | `awgn(None)->awgn(-8.0)` | `mamba2` | 64.90±14.54 | [46.84, 82.96] |
| ottawa_disjoint | `awgn(None)->awgn(-8.0)` | `mamba2_frozen` | 23.68±6.25 | [15.92, 31.45] |
| ottawa_disjoint | `awgn(None)->awgn(-8.0)` | `s4d` | 46.90±14.76 | [28.57, 65.22] |
| ottawa_disjoint | `awgn(None)->awgn(-8.0)` | `tcn_glu` | 72.00±7.33 | [62.91, 81.10] |
| ottawa_disjoint | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | `bm3` | 98.00±0.57 | [97.29, 98.71] |
| ottawa_disjoint | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | `bm3_frozen_all` | 97.73±0.92 | [96.59, 98.87] |
| ottawa_disjoint | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | `bm3_frozen_nogate` | 71.00±4.78 | [65.07, 76.94] |
| ottawa_disjoint | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | `mamba2` | 98.96±0.55 | [98.28, 99.64] |
| ottawa_disjoint | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | `mamba2_frozen` | 99.12±0.07 | [99.03, 99.21] |
| ottawa_disjoint | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | `s4d` | 74.38±1.87 | [72.07, 76.70] |
| ottawa_disjoint | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | `tcn_glu` | 99.71±0.24 | [99.41, 100.00] |
| xjtu_fwd | `awgn(0.0)->awgn(-6.0)` | `bm3` | 40.05±0.03 | [40.01, 40.08] |
| xjtu_fwd | `awgn(0.0)->awgn(-6.0)` | `bm3_frozen_all` | 43.98±5.40 | [37.27, 50.68] |
| xjtu_fwd | `awgn(0.0)->awgn(-6.0)` | `bm3_frozen_nogate` | 40.81±1.73 | [38.67, 42.95] |
| xjtu_fwd | `awgn(0.0)->awgn(-6.0)` | `mamba2` | 40.04±0.00 | [40.04, 40.04] |
| xjtu_fwd | `awgn(0.0)->awgn(-6.0)` | `mamba2_frozen` | 39.94±0.12 | [39.79, 40.09] |
| xjtu_fwd | `awgn(0.0)->awgn(-6.0)` | `s4d` | 40.09±0.12 | [39.94, 40.24] |
| xjtu_fwd | `awgn(0.0)->awgn(-6.0)` | `tcn_glu` | 40.04±0.00 | [40.04, 40.04] |
| xjtu_fwd | `awgn(0.0)->pink_impulsive(-4.0)` | `bm3` | 44.79±7.46 | [35.52, 54.05] |
| xjtu_fwd | `awgn(0.0)->pink_impulsive(-4.0)` | `bm3_frozen_all` | 52.90±15.29 | [33.92, 71.88] |
| xjtu_fwd | `awgn(0.0)->pink_impulsive(-4.0)` | `bm3_frozen_nogate` | 44.80±4.31 | [39.45, 50.15] |
| xjtu_fwd | `awgn(0.0)->pink_impulsive(-4.0)` | `mamba2` | 50.05±10.43 | [37.10, 63.01] |
| xjtu_fwd | `awgn(0.0)->pink_impulsive(-4.0)` | `mamba2_frozen` | 37.99±13.55 | [21.17, 54.81] |
| xjtu_fwd | `awgn(0.0)->pink_impulsive(-4.0)` | `s4d` | 42.94±2.74 | [39.54, 46.34] |
| xjtu_fwd | `awgn(0.0)->pink_impulsive(-4.0)` | `tcn_glu` | 43.33±2.31 | [40.47, 46.19] |
| xjtu_fwd | `awgn(None)->awgn(-8.0)` | `bm3` | 56.86±13.24 | [40.42, 73.29] |
| xjtu_fwd | `awgn(None)->awgn(-8.0)` | `bm3_frozen_all` | 52.33±8.15 | [42.22, 62.45] |
| xjtu_fwd | `awgn(None)->awgn(-8.0)` | `bm3_frozen_nogate` | 43.59±9.40 | [31.92, 55.26] |
| xjtu_fwd | `awgn(None)->awgn(-8.0)` | `mamba2` | 41.90±1.35 | [40.22, 43.57] |
| xjtu_fwd | `awgn(None)->awgn(-8.0)` | `mamba2_frozen` | 42.01±3.16 | [38.09, 45.93] |
| xjtu_fwd | `awgn(None)->awgn(-8.0)` | `s4d` | 45.82±4.32 | [40.46, 51.18] |
| xjtu_fwd | `awgn(None)->awgn(-8.0)` | `tcn_glu` | 41.69±0.72 | [40.80, 42.58] |
| xjtu_fwd | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | `bm3` | 66.37±5.35 | [59.73, 73.01] |
| xjtu_fwd | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | `bm3_frozen_all` | 75.91±2.84 | [72.38, 79.43] |
| xjtu_fwd | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | `bm3_frozen_nogate` | 56.28±13.98 | [38.93, 73.64] |
| xjtu_fwd | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | `mamba2` | 49.40±1.44 | [47.61, 51.18] |
| xjtu_fwd | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | `mamba2_frozen` | 51.44±2.53 | [48.30, 54.59] |
| xjtu_fwd | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | `s4d` | 57.02±2.86 | [53.47, 60.57] |
| xjtu_fwd | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | `tcn_glu` | 57.93±1.29 | [56.32, 59.53] |
