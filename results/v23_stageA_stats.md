# Stage A Forensic Statistical Audit (v2.3)

## 1. Phase 4 Complete 24-Contrast Holm-Bonferroni Family

| Dataset | Regime | Contrast | Δ (pp) | 95% CI | p_raw | p_holm (24) | k/5 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| ottawa_disjoint | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | CSG-SSM3 - BM3 | -0.27 | [-1.13, +0.59] | 0.4341 | 1.0000 | 2/5 |
| ottawa_disjoint | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | BM3-NoGate - CSG-SSM3 | -26.73 | [-33.56, -19.89] | 0.0004 | 0.0098 | 0/5 |
| ottawa_disjoint | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | CSG-SSM2 - Mamba2 | +0.16 | [-0.53, +0.85] | 0.5522 | 1.0000 | 3/5 |
| ottawa_disjoint | `awgn(0.0)->pink_impulsive(-4.0)` | CSG-SSM3 - BM3 | -1.75 | [-8.95, +5.45] | 0.5373 | 1.0000 | 2/5 |
| ottawa_disjoint | `awgn(0.0)->pink_impulsive(-4.0)` | BM3-NoGate - CSG-SSM3 | -13.46 | [-27.88, +0.95] | 0.0605 | 0.9675 | 0/5 |
| ottawa_disjoint | `awgn(0.0)->pink_impulsive(-4.0)` | CSG-SSM2 - Mamba2 | -1.12 | [-2.26, +0.02] | 0.0528 | 0.8980 | 0/5 |
| ottawa_disjoint | `awgn(0.0)->awgn(-6.0)` | CSG-SSM3 - BM3 | -29.16 | [-52.15, -6.17] | 0.0244 | 0.4881 | 0/5 |
| ottawa_disjoint | `awgn(0.0)->awgn(-6.0)` | BM3-NoGate - CSG-SSM3 | -2.74 | [-7.42, +1.94] | 0.1795 | 1.0000 | 0/5 |
| ottawa_disjoint | `awgn(0.0)->awgn(-6.0)` | CSG-SSM2 - Mamba2 | +24.57 | [-2.20, +51.35] | 0.0634 | 0.9675 | 5/5 |
| ottawa_disjoint | `awgn(None)->awgn(-8.0)` | CSG-SSM3 - BM3 | +2.39 | [-8.42, +13.20] | 0.5723 | 1.0000 | 4/5 |
| ottawa_disjoint | `awgn(None)->awgn(-8.0)` | BM3-NoGate - CSG-SSM3 | -19.72 | [-26.81, -12.62] | 0.0015 | 0.0350 | 0/5 |
| ottawa_disjoint | `awgn(None)->awgn(-8.0)` | CSG-SSM2 - Mamba2 | -41.22 | [-63.97, -18.47] | 0.0073 | 0.1539 | 0/5 |
| xjtu_fwd | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | CSG-SSM3 - BM3 | +9.54 | [+4.46, +14.62] | 0.0065 | 0.1422 | 5/5 |
| xjtu_fwd | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | BM3-NoGate - CSG-SSM3 | -19.62 | [-37.24, -2.01] | 0.0365 | 0.6932 | 1/5 |
| xjtu_fwd | `pink_impulsive(-6.0)->pink_impulsive(-6.0)` | CSG-SSM2 - Mamba2 | +2.05 | [+0.17, +3.92] | 0.0391 | 0.7030 | 5/5 |
| xjtu_fwd | `awgn(0.0)->pink_impulsive(-4.0)` | CSG-SSM3 - BM3 | +8.11 | [-8.40, +24.62] | 0.2444 | 1.0000 | 5/5 |
| xjtu_fwd | `awgn(0.0)->pink_impulsive(-4.0)` | BM3-NoGate - CSG-SSM3 | -8.09 | [-28.51, +12.32] | 0.3327 | 1.0000 | 2/5 |
| xjtu_fwd | `awgn(0.0)->pink_impulsive(-4.0)` | CSG-SSM2 - Mamba2 | -12.07 | [-30.04, +5.91] | 0.1358 | 1.0000 | 1/5 |
| xjtu_fwd | `awgn(0.0)->awgn(-6.0)` | CSG-SSM3 - BM3 | +3.93 | [-2.79, +10.65] | 0.1799 | 1.0000 | 2/5 |
| xjtu_fwd | `awgn(0.0)->awgn(-6.0)` | BM3-NoGate - CSG-SSM3 | -3.17 | [-8.74, +2.41] | 0.1898 | 1.0000 | 0/5 |
| xjtu_fwd | `awgn(0.0)->awgn(-6.0)` | CSG-SSM2 - Mamba2 | -0.09 | [-0.24, +0.05] | 0.1517 | 1.0000 | 0/5 |
| xjtu_fwd | `awgn(None)->awgn(-8.0)` | CSG-SSM3 - BM3 | -4.52 | [-13.45, +4.41] | 0.2324 | 1.0000 | 1/5 |
| xjtu_fwd | `awgn(None)->awgn(-8.0)` | BM3-NoGate - CSG-SSM3 | -8.74 | [-26.83, +9.35] | 0.2507 | 1.0000 | 2/5 |
| xjtu_fwd | `awgn(None)->awgn(-8.0)` | CSG-SSM2 - Mamba2 | +0.11 | [-3.11, +3.33] | 0.9295 | 1.0000 | 2/5 |

## 2. Tier 2 Complete Holm-Bonferroni Family

| Block | Contrast | Δ (pp) | 95% CI | p_raw | p_holm_block | p_holm_global |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| T2A | `T2A_ottawa_awgn-6_rmsnorm_vs_nogate` | +0.36 | [-1.87, +2.60] | 0.67492 | 0.67492 | 1.00000 |
| T2A | `T2A_ottawa_awgn-6_rmsnorm_vs_csgssm3` | -22.28 | [-25.18, -19.38] | 0.00003 | 0.00011 | 0.00050 |
| T2A | `T2A_ottawa_pink-6_rmsnorm_vs_nogate` | +2.29 | [-0.77, +5.35] | 0.10616 | 0.21233 | 0.42466 |
| T2A | `T2A_ottawa_pink-6_rmsnorm_vs_csgssm3` | -24.44 | [-32.51, -16.36] | 0.00110 | 0.00330 | 0.01429 |
| T2B | `T2B_ottawa_disjoint_awgn-6_gateds4d_vs_s4d` | +8.49 | [+3.78, +13.20] | 0.00745 | 0.05219 | 0.07455 |
| T2B | `T2B_ottawa_disjoint_awgn-6_gateds4d_vs_csgssm3` | +3.63 | [+2.35, +4.90] | 0.00139 | 0.01116 | 0.01674 |
| T2B | `T2B_ottawa_disjoint_pink_impulsive-6_gateds4d_vs_s4d` | +25.16 | [+22.92, +27.41] | 0.00001 | 0.00007 | 0.00011 |
| T2B | `T2B_ottawa_disjoint_pink_impulsive-6_gateds4d_vs_csgssm3` | +1.82 | [+0.65, +2.98] | 0.01232 | 0.07392 | 0.11088 |
| T2B | `T2B_ottawa_disjoint_pink-6_m2nogate_vs_m2frozen` | -1.53 | [-2.97, -0.08] | 0.04256 | 0.18623 | 0.29796 |
| T2B | `T2B_ottawa_disjoint_pink-6_tcnnogate_vs_tcnglu` | -0.29 | [-0.57, -0.02] | 0.04014 | 0.18623 | 0.29796 |
| T2B | `T2B_xjtu_fwd_awgn-6_gateds4d_vs_s4d` | -56.63 | [-70.47, -42.79] | 0.00034 | 0.00308 | 0.00513 |
| T2B | `T2B_xjtu_fwd_awgn-6_gateds4d_vs_csgssm3` | -58.42 | [-69.15, -47.68] | 0.00011 | 0.00123 | 0.00190 |
| T2B | `T2B_xjtu_fwd_pink_impulsive-6_gateds4d_vs_s4d` | -6.84 | [-13.03, -0.66] | 0.03725 | 0.18623 | 0.29796 |
| T2B | `T2B_xjtu_fwd_pink_impulsive-6_gateds4d_vs_csgssm3` | -25.73 | [-31.48, -19.98] | 0.00024 | 0.00241 | 0.00386 |
| T2B | `T2B_xjtu_fwd_pink-6_m2nogate_vs_m2frozen` | -2.08 | [-4.31, +0.14] | 0.05998 | 0.18623 | 0.29990 |
| T2B | `T2B_xjtu_fwd_pink-6_tcnnogate_vs_tcnglu` | -2.64 | [-8.30, +3.02] | 0.26511 | 0.26511 | 0.79532 |
| T2D | `T2D_xjtu_res-6_csgssm3_vs_bm3` | -1.26 | [-12.53, +10.02] | 0.77204 | 0.77204 | 1.00000 |
| T2D | `T2D_xjtu_res-6_nogate_vs_csgssm3` | -25.50 | [-35.19, -15.80] | 0.00187 | 0.00374 | 0.02059 |
| T2D | `T2D_xjtu_res-6_csgssm3_vs_tcnglu` | +28.12 | [+19.64, +36.60] | 0.00077 | 0.00232 | 0.01084 |

## 3. TOST Equivalence Check (T2-D: CSG-SSM3 vs BM3)

- Paired Δ = **-1.26 pp**, 95% CI `[-12.53, +10.02]`, 90% CI `[-9.92, +7.40]`, p_raw = `0.7720`
- Margin ±5 pp: p_TOST = `0.2045` → equivalent=False
- Margin ±10 pp: p_TOST = `0.0489` → equivalent=True
- Margin ±15 pp: p_TOST = `0.0138` → equivalent=True

## 4. PU Artificial vs Real Composition Audit

- Train (N15_M07_F10 (1500 rpm)): **8/12 artificial**, 4/12 real
- Test (N09_M07_F10 (900 rpm)): **3/8 artificial**, 5/8 real
