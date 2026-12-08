# Paper 9 v2.4 — Unified Control Summary (80 Runs + U3 Alignment Probe)

## U1. Strictly Same-Trainer (85% Source Split) Budget × Warmup × Peak LR

| Dataset | Arm | 50ep w0 (3e-4) | 50ep w5 (3e-4) | 150ep w0 (3e-4) | 150ep w5 (3e-4) | 150ep w5 (1e-3) | ΔBudget (150w0−50w0) | ΔWarmup (50w5−50w0) | ΔLR (1e-3−3e-4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ottawa_disjoint | `s4d` | 38.88±5.73 | 39.85±4.65 | 69.61±5.78 | 67.38±6.92 | 90.68±1.53 | +30.72 (p=0.0022) | +0.97 (p=0.3110) | +23.30 (p=0.0011) |
| xjtu_fwd | `bm3_frozen_nogate` | 55.09±4.39 | 55.01±4.73 | 70.27±12.59 | 73.84±13.29 | 90.22±1.37 | +15.18 (p=0.0190) | -0.08 (p=0.8883) | +16.38 (p=0.0488) |

## U2. Single-Batch Unified Resonant-Impulse Benchmark (xjtu_fwd −6 dB, identical windows & injector)

### U2a. Exact 2×2 Selectivity × Gating Factorial & Per-Seed Interaction

- Sel+Gate (`bm3`): **74.84 ± 3.83%** (95% CI `[70.08, 79.59]`)
- Frozen+Gate (`CSG-SSM3`): **74.14 ± 7.17%** (95% CI `[65.24, 83.04]`)
- Sel+NoGate (`bm3_selective_nogate`): **71.97 ± 9.34%** (95% CI `[60.38, 83.56]`)
- Frozen+NoGate (`bm3_frozen_nogate`): **53.82 ± 2.36%** (95% CI `[50.89, 56.76]`)
- Paired `CSG-SSM3 − BM3`: **-0.69 pp** (95% CI `[-11.86, 10.47]`, 90% CI `[-9.27, 7.88]`, $p=0.8713$)
- Paired `Sel+NoGate − BM3`: **-2.87 pp** (95% CI `[-11.45, 5.71]`, $p=0.4056$)
- Paired `Frozen+NoGate − CSG-SSM3`: **-20.32 pp** (95% CI `[-28.8, -11.84]`, $p=0.0026$)
- Paired `Sel+NoGate − Frozen+NoGate`: **+18.14 pp** (95% CI `[4.04, 32.24]`, $p=0.0233$)
- **2×2 Interaction `(Sel+Gate − Frozen+Gate) − (Sel+NoGate − Frozen+NoGate)`**: **-17.45 pp** (95% CI `[-27.8, -7.1]`, $p=0.0094$, 5/5 negative = sub-additive redundancy)

### U2b. Source-Val-Selected Multi-RF TCN & Band-Selected Hilbert SES-MLP (identical resonant windows)

| Arm | RF / Band | Selected LR | Source Val F1 | Target Test Macro-F1 | Δ(CSG-SSM3 − Arm) | p_raw |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `tcn_glu` | 5.0 ms | 0.0001 | 94.97 | 57.42±2.02 | +16.72 [8.22, 25.22] | 0.0055 |
| `tcn_glu_med` | 16.4 ms | 0.0001 | 95.96 | 57.89±1.51 | +16.25 [6.88, 25.63] | 0.0086 |
| `tcn_glu_wide` | 53.2 ms | 0.0003 | 96.14 | 53.68±3.73 | +20.46 [7.17, 33.74] | 0.0129 |
| `band_ses_mlp` | [3000, 6000] Hz | — | — | 40.97±0.14 | +33.17 [24.36, 41.98] | 0.0005 |

## U3. Shock-Timestamp Alignment & Distribution-Preserving Time-Shuffled Gating

- Intact `CSG-SSM3` Test Macro-F1: **69.30%**
- Time-shuffled gating (5 permutations, identical marginal distribution): **40.04 ± 0.00%** (Δ = **-29.26 pp**)
| Layer | `|y_ssm|` Shock/BG | `|silu(z)|` Shock/BG | `|y*g|` Shock/BG |
| :---: | :---: | :---: | :---: |
| L0 | 0.9092 | 1.0813 | 1.0141 |
| L1 | 0.7927 | 1.0600 | 0.8360 |
| L2 | 0.7878 | 0.9783 | 0.7915 |
| L3 | 0.9684 | 0.9472 | 0.8895 |

## U4. Paderborn Real→Real Disjoint & Speed-Normalized Order-Domain SES-MLP (0 dB AWGN)

| Split | Arm | Test Macro-F1 (mean ± SD) | 95% CI |
| :--- | :--- | :---: | :---: |
| `pu_same_speed_real2real` | `bm3_frozen_all` | 40.43±0.69 | [39.57, 41.29] |
| `pu_same_speed_real2real` | `hilbert_ses_mlp` | 33.36±0.54 | [32.68, 34.03] |
| `pu_same_bearing_speed` | `order_ses_mlp` | 59.03±3.29 | [54.94, 63.12] |
| `pu_expanded_disjoint` | `order_ses_mlp` | 43.13±4.76 | [37.21, 49.04] |
