# Paper 9 v2.3 — Stage B Complete Statistical Summary (245 runs + Gating Probe)

## B1. Controlled Training Dynamics (Fixed lr=3e-4, -6 dB AWGN)

### B1a. Same-Trajectory Checkpoints (ep 50 / 100 / 150, warmup=5)

| Dataset | Arm | ep50 | ep100 | ep150 | Δ(150−50) | p_raw |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| ottawa_disjoint | `bm3` | 95.25±1.30 | 94.80±1.23 | 94.91±1.28 | -0.34 [-1.12,+0.44] | 0.2903 |
| ottawa_disjoint | `bm3_frozen_all` | 93.93±0.56 | 94.85±0.88 | 94.69±0.72 | +0.77 [-0.32,+1.85] | 0.1214 |
| ottawa_disjoint | `bm3_frozen_nogate` | 62.04±11.00 | 66.84±8.41 | 67.84±7.20 | +5.79 [-0.22,+11.80] | 0.0555 |
| ottawa_disjoint | `s4d` | 55.28±8.55 | 66.43±6.60 | 67.38±6.92 | +12.10 [+5.91,+18.29] | 0.0056 |
| xjtu_fwd | `bm3` | 83.20±1.15 | 82.77±1.54 | 82.65±1.40 | -0.55 [-1.78,+0.69] | 0.2859 |
| xjtu_fwd | `bm3_frozen_all` | 85.68±4.50 | 84.22±1.50 | 84.00±1.50 | -1.68 [-6.57,+3.20] | 0.3926 |
| xjtu_fwd | `bm3_frozen_nogate` | 60.99±7.74 | 72.78±13.29 | 73.84±13.29 | +12.85 [+1.49,+24.20] | 0.0348 |
| xjtu_fwd | `s4d` | 63.88±2.38 | 63.30±3.02 | 63.61±2.51 | -0.28 [-1.39,+0.84] | 0.5283 |

### B1b. 2×2 Budget (50 vs 150) × Warmup (0 vs 5) Isolation (Fixed lr=3e-4)

| Dataset | Arm | ep50_w0 (Proto A) | ep50_w5 | ep150_w0 | ep150_w5 | Proto B (tuned LR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| ottawa_disjoint | `s4d` | 42.96±5.71 | 39.85±4.65 | 69.61±5.78 | 67.38±6.92 | 90.10±3.54 |
| ottawa_disjoint | `bm3_frozen_nogate` | 61.68±10.08 | 62.13±10.06 | 67.31±7.11 | 67.84±7.20 | 72.32±2.79 |
| xjtu_fwd | `s4d` | 68.54±2.51 | 63.79±6.37 | 64.03±1.48 | 63.61±2.51 | 84.37±5.23 |
| xjtu_fwd | `bm3_frozen_nogate` | 56.17±3.36 | 55.01±4.73 | 70.27±12.59 | 73.84±13.29 | 90.28±1.23 |

## B2. XJTU-SY Multi-Physical-Bearing Splits (xjtu_rev & xjtu_fold3, -6 dB)

| Split | Noise | Arm | Macro-F1 | OR F1 (c0) | IR F1 (c1) | Per-Bearing Acc (mean %) |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| xjtu_rev | awgn | `bm3` | 77.16±1.54 | 91.84 | 62.47 | Bearing2_1:93.5, Bearing2_2:84.2, Bearing2_4:88.6, Bearing2_5:86.4 |
| xjtu_rev | awgn | `bm3_frozen_all` | 75.36±2.47 | 90.80 | 59.92 | Bearing2_1:93.3, Bearing2_2:81.5, Bearing2_4:86.1, Bearing2_5:85.5 |
| xjtu_rev | awgn | `bm3_frozen_nogate` | 63.71±8.25 | 83.21 | 44.20 | Bearing2_1:81.2, Bearing2_2:67.7, Bearing2_4:77.1, Bearing2_5:77.1 |
| xjtu_rev | awgn | `tcn_glu` | 74.84±1.85 | 90.82 | 58.87 | Bearing2_1:89.9, Bearing2_2:80.7, Bearing2_4:80.6, Bearing2_5:87.2 |
| xjtu_rev | resonant_impulsive | `bm3` | 52.28±3.40 | 68.80 | 35.75 | Bearing2_1:97.6, Bearing2_2:91.4, Bearing2_4:99.9, Bearing2_5:21.2 |
| xjtu_rev | resonant_impulsive | `bm3_frozen_all` | 48.42±3.57 | 63.78 | 33.07 | Bearing2_1:97.0, Bearing2_2:87.0, Bearing2_4:99.9, Bearing2_5:14.3 |
| xjtu_rev | resonant_impulsive | `bm3_frozen_nogate` | 41.05±0.98 | 55.31 | 26.78 | Bearing2_1:85.4, Bearing2_2:73.0, Bearing2_4:95.3, Bearing2_5:9.9 |
| xjtu_rev | resonant_impulsive | `tcn_glu` | 47.30±1.77 | 64.93 | 29.68 | Bearing2_1:82.9, Bearing2_2:93.1, Bearing2_4:100.0, Bearing2_5:13.6 |
| xjtu_fold3 | awgn | `bm3` | 84.59±2.42 | 94.92 | 74.26 | Bearing1_2:97.6, Bearing1_3:95.7, Bearing2_4:92.7, Bearing2_5:89.4, Bearing3_4:80.4, Bearing3_5:94.3 |
| xjtu_fold3 | awgn | `bm3_frozen_all` | 84.26±1.31 | 94.44 | 74.08 | Bearing1_2:96.1, Bearing1_3:92.2, Bearing2_4:89.8, Bearing2_5:87.0, Bearing3_4:85.9, Bearing3_5:94.4 |
| xjtu_fold3 | awgn | `bm3_frozen_nogate` | 48.75±1.86 | 68.41 | 29.09 | Bearing1_2:73.1, Bearing1_3:70.0, Bearing2_4:62.3, Bearing2_5:39.8, Bearing3_4:59.1, Bearing3_5:52.9 |
| xjtu_fold3 | awgn | `tcn_glu` | 52.11±1.52 | 83.97 | 20.24 | Bearing1_2:99.3, Bearing1_3:91.2, Bearing2_4:93.9, Bearing2_5:78.3, Bearing3_4:22.2, Bearing3_5:61.5 |
| xjtu_fold3 | resonant_impulsive | `bm3` | 68.64±2.10 | 84.34 | 52.94 | Bearing1_2:100.0, Bearing1_3:100.0, Bearing2_4:99.9, Bearing2_5:31.9, Bearing3_4:86.6, Bearing3_5:98.3 |
| xjtu_fold3 | resonant_impulsive | `bm3_frozen_all` | 61.33±1.54 | 78.22 | 44.45 | Bearing1_2:100.0, Bearing1_3:100.0, Bearing2_4:100.0, Bearing2_5:10.5, Bearing3_4:82.0, Bearing3_5:95.9 |
| xjtu_fold3 | resonant_impulsive | `bm3_frozen_nogate` | 55.87±0.99 | 73.90 | 37.84 | Bearing1_2:98.7, Bearing1_3:98.7, Bearing2_4:97.4, Bearing2_5:9.1, Bearing3_4:74.1, Bearing3_5:77.8 |
| xjtu_fold3 | resonant_impulsive | `tcn_glu` | 61.94±2.54 | 82.57 | 41.31 | Bearing1_2:100.0, Bearing1_3:100.0, Bearing2_4:100.0, Bearing2_5:41.5, Bearing3_4:61.9, Bearing3_5:83.8 |

### B2 Paired Contrasts (Holm-Bonferroni across 12 B2 contrasts)

| Split | Noise | Contrast | Δ (pp) | 95% CI | p_raw | p_holm |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| xjtu_rev | awgn | CSG-SSM3 - BM3 | -1.80 | [-3.50,-0.10] | 0.0424 | 0.2245 |
| xjtu_rev | awgn | NoGate - CSG-SSM3 | -11.65 | [-22.20,-1.10] | 0.0374 | 0.2245 |
| xjtu_rev | awgn | CSG-SSM3 - TCN-GLU | +0.51 | [-4.27,+5.30] | 0.7804 | 1.0000 |
| xjtu_rev | resonant_impulsive | CSG-SSM3 - BM3 | -3.85 | [-7.16,-0.55] | 0.0317 | 0.2218 |
| xjtu_rev | resonant_impulsive | NoGate - CSG-SSM3 | -7.38 | [-10.97,-3.79] | 0.0047 | 0.0373 |
| xjtu_rev | resonant_impulsive | CSG-SSM3 - TCN-GLU | +1.12 | [-2.70,+4.93] | 0.4616 | 1.0000 |
| xjtu_fold3 | awgn | CSG-SSM3 - BM3 | -0.33 | [-3.41,+2.75] | 0.7803 | 1.0000 |
| xjtu_fold3 | awgn | NoGate - CSG-SSM3 | -35.51 | [-38.37,-32.64] | 0.0000 | 0.0000 |
| xjtu_fold3 | awgn | CSG-SSM3 - TCN-GLU | +32.15 | [+28.99,+35.31] | 0.0000 | 0.0001 |
| xjtu_fold3 | resonant_impulsive | CSG-SSM3 - BM3 | -7.31 | [-10.39,-4.22] | 0.0028 | 0.0278 |
| xjtu_fold3 | resonant_impulsive | NoGate - CSG-SSM3 | -5.47 | [-7.87,-3.06] | 0.0032 | 0.0290 |
| xjtu_fold3 | resonant_impulsive | CSG-SSM3 - TCN-GLU | -0.61 | [-3.66,+2.45] | 0.6113 | 1.0000 |

## B3. Complete 2×2 Selectivity × Gating Table (-6 dB)

| Dataset | Noise | Sel+Gate (BM3) | Frozen+Gate (CSG-SSM3) | Sel+NoGate (NEW) | Frozen+NoGate | Δ(SelNoGate−BM3) | Δ(SelNoGate−FrozenNoGate) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ottawa_disjoint | awgn | 96.16±1.17 | 94.96±0.79 | 96.16±1.11 | 72.32±2.79 | -0.00 (p=0.9862) | +23.84 (p=0.0000) |
| ottawa_disjoint | pink_impulsive | 98.00±0.57 | 97.73±0.92 | 93.37±3.00 | 71.00±4.78 | -4.63 (p=0.0402) | +22.36 (p=0.0005) |
| xjtu_fwd | awgn | 82.62±3.96 | 86.15±0.76 | 83.76±1.91 | 90.28±1.23 | +1.15 (p=0.6171) | -6.52 (p=0.0002) |
| xjtu_fwd | resonant_impulsive | 78.95±7.30 | 77.69±6.85 | 69.34±11.88 | 52.19±1.02 | -9.61 (p=0.0664) | +17.15 (p=0.0289) |

### B3b. Direct Forward Gating Activation Probe (CSG-SSM3, Mean Across 4 Layers)

| Dataset | Input Cond | std(y_ssm) | std(silu(z)) | std(y*g) | crest(y_ssm) | crest(y*g) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| xjtu_fwd | `clean` | 66.7737 | 0.3206 | 36.6012 | 1.61 | 3.47 |
| xjtu_fwd | `awgn_-6dB` | 46.0683 | 0.3190 | 16.9876 | 1.69 | 4.17 |
| xjtu_fwd | `resonant_-6dB` | 62.0887 | 0.3427 | 30.8085 | 1.72 | 3.79 |
| ottawa_disjoint | `clean` | 172.9988 | 0.3229 | 65.8794 | 0.95 | 0.73 |
| ottawa_disjoint | `awgn_-6dB` | 49.2630 | 0.3506 | 23.5566 | 1.96 | 4.64 |
| ottawa_disjoint | `resonant_-6dB` | 99.1359 | 0.3320 | 41.7475 | 1.61 | 3.48 |

## B4. Wide-RF TCN-GLU (RF=53.2 ms) & Resonant-Impulse Parameter Sensitivity (xjtu_fwd -6 dB)

### B4a. Wide-RF TCN-GLU vs Standard TCN-GLU (5 ms) & CSG-SSM3

| Noise | `tcn_glu` (5 ms) | `tcn_glu_wide` (53.2 ms) | `CSG-SSM3` | Δ(CSG − TCN_wide) | p_raw |
| :--- | :---: | :---: | :---: | :---: | :---: |
| awgn | 55.91±1.63 | 22.67±6.55 | 86.15±0.76 | +63.48 [+55.78,+71.18] | 0.0000 |
| pink_impulsive | 57.93±1.29 | 42.27±6.51 | 75.91±2.84 | +33.64 [+26.41,+40.87] | 0.0002 |
| resonant_impulsive | 49.57±1.29 | 54.43±4.20 | 77.69±6.85 | +23.26 [+12.96,+33.55] | 0.0033 |

### B4b. Resonant-Impulse Parameter Sensitivity Sweep (xjtu_fwd -6 dB)

| Regime | `CSG-SSM3` | `BM3-NoGate` | `tcn_glu_wide` | Δ(NoGate−CSG) | Δ(CSG−TCN_wide) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `res_fast_2k_0.5ms` | 53.09±3.83 | 54.65±5.59 | 60.45±3.11 | +1.56 (p=0.7076) | -7.36 (p=0.0505) |
| `res_heavy_6k_3.0ms` | 63.89±4.21 | 53.32±4.10 | 48.07±4.05 | -10.57 (p=0.0165) | +15.82 (p=0.0048) |

## B5. Paderborn (PU) Compound-Shift Factor Disentanglement (0 dB AWGN)

| Split | Shift Type | `CSG-SSM3` | `Hilbert SES-MLP` |
| :--- | :--- | :---: | :---: |
| `pu_same_speed_art2real` | Same 1500 rpm, artificial → real bearings | 39.00±1.96 | 68.69±0.25 |
| `pu_same_bearing_speed` | Same real bearings, 1500 → 900 rpm (-40% speed) | 78.49±2.97 | 53.19±0.93 |
