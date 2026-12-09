# Paper09 — Disentangling Trainability, Selectivity, and Gating in Selective State Space Models for Noisy Bearing Fault Diagnosis

Official reproducibility repository for **Paper 9 (`v2.11`, target: *Mechanical Systems and Signal Processing*)**, containing all source code, unit tests, Colab execution notebooks, 1,253 valid audited raw JSONL/JSON logs (+ 2 forward/perturbation gating probes; 10 archived no-op `T2-A` runs excluded from default runner & analysis), statistical audit scripts, and 600 DPI figures.

## 1. Repository Layout

- `v2/` — Unified v2/v2.4 training, noise-regime, cross-architecture, statistical analysis, and figure-generation pipeline:
  - `v2/models/ssm_family.py` — Unified `PreNormSeqBackbone` across Mamba-1, Mamba-2, Mamba-3 (BM3), CSG-SSM1/2/3, S4D, and TCN-GLU
  - `v2/datasets_v2.py` — Bearing-disjoint & cross-condition loaders (`XJTU-SY`, `Ottawa`, `SEU`, `Paderborn/PU`)
  - `v2/run_v2_suite.py` — Pre-specified Phases 1–5 runner (822 runs)
  - `v2/run_tier2_controls.py` — Tier 2 mechanistic controls (106 valid runs: `T2-B` independent Gated-S4D & non-BM3 NoGate, `T2-C` Hilbert SES-MLP, `T2-D` damped-sinusoid resonant impulses; 10 archived no-op `T2-A` runs excluded after code audit)
  - `v2/run_v23_controls.py` — Stage B MSSP revision controls (245 runs + 1 forward activation probe: `B1` 2×2 budget×warmup, `B2` multi-bearing XJTU-SY `xjtu_rev`/`xjtu_fold3`, `B3` complete 2×2 Selectivity×Gating + probe, `B4` 53.2 ms wide-RF TCN & resonant sensitivity, `B5` Paderborn double dissociation)
  - `v2/run_v24_unified.py` — Stage C (`v2.4`) unified single-batch controls (80 runs + 1 shock-alignment / time-shuffled gating probe: `U1` same-trainer budget×warmup×LR, `U2` single-batch 2×2 resonant factorial + multi-RF TCN + band-selected SES-MLP, `U3` shock-alignment & time-shuffled gating perturbation, `U4` Paderborn `real2real` + speed-normalized `order_ses_mlp`)
  - `v2/analyze_*.py` & `v2/generate_figures_*.py` — Deterministic statistical tables (Holm-Bonferroni, $\pm 5\text{ pp}$ TOST equivalence, bearing-equal-weighted accuracy, per-bearing/per-class F1) and 600 DPI figures
  - `v2/colab/` — Ready-to-run Colab L4/A100 notebooks (`Paper9_v2_Colab_Runner.ipynb`, `Paper9_v2_Tier2_Controls.ipynb`, `Paper9_v23_MSSP_Controls.ipynb`, `Paper9_v24_Unified_Controls.ipynb`)
- `bearmamba3/`, `recheck/`, `bm3_*.py`, `models_extended.py` — Mamba-3 / S4D / Paderborn / XJTU-SY backend modules
- `results/` — Complete raw JSONL/JSON logs for all **1,253 valid runs + 2 mechanistic probes** (plus 10 archived no-op `T2-A` runs) and verified summary tables
- `manuscript/` — LaTeX source (`main_v2_11.tex`, `references_v2.bib`, 51 verified references), compiled PDF (`main_v2_11.pdf`), and 600 DPI figures (`figures/fig1`–`fig6`, including `fig5_v24_unified_2x2` & `fig6_v24_u3_u4_controls`)
- `SHA256SUMS.txt` — Cryptographic checksums for all raw result logs, manuscript PDF, and figures

## 2. Complete 1,253-Run Valid Inventory (+ 2 Probes; 10 Archived No-Op `T2-A` Runs Excluded)

| Tier | Module | Runs | Designation | Raw Output File |
| :--- | :--- | :---: | :--- | :--- |
| Core (822) | Phase 1: Physical-Unit Audit & G1 Gate | 14 | Pre-specified | `results/phase1_g1_smoke.jsonl` |
| Core (822) | Phase 2: Dual Protocol (A vs. B, 3 datasets) | 300 | Pre-specified | `results/phase2_dual_protocol.jsonl` |
| Core (822) | Phase 3: Cross-Architecture (M1/M2/M3/TCN) | 220 | Pre-specified | `results/phase3_cross_arch.jsonl` |
| Core (822) | Phase 4: 4-Regime Non-Gaussian & OOD Matrix | 280 | Pre-specified | `results/phase4_noise_ood.jsonl` |
| Core (822) | Phase 5: GPU/CPU Efficiency Profiles (8 arms) | 8 | Pre-specified | `results/phase5_efficiency.json` |
| Tier 2 (106) | `T2-B/C/D` + `Gated-S4D` Efficiency (10 `T2-A` no-op excl.) | 105 + 1 | Revision control | `results/tier2_controls.jsonl` |
| v2.3 (245+1) | `B1–B5` Controlled Disentanglement + Gating Probe | 245 + 1 | Revision control | `results/v23_controls.jsonl`, `results/v23_gating_probe.json` |
| v2.4 (80+1) | `U1–U4` Unified Single-Batch Controls + Shock/Shuffle Probe | 80 + 1 | Revision control | `results/v24_unified_controls.jsonl`, `results/v24_u3_gating_alignment.json` |
| **Total** | **Valid Audited Evaluations (+ 2 Mechanistic Probes)** | **1,253** | **Full provenance** | `SHA256SUMS.txt` |

## 3. Fast Reproduction (Tables & Figures from Archived Logs, CPU-Only)

```bash
pip install -r requirements.txt

# 1. Recompute all statistical summaries, Holm-Bonferroni & TOST tables
python v2/analyze_v2.py
python v2/analyze_v21_suppl.py
python v2/analyze_tier2.py
python v2/analyze_v23_stageA.py
python v2/analyze_v23_full.py
python v2/analyze_v24_b2_tost.py
python v2/analyze_v24_unified.py

# 2. Regenerate v2.4 600 DPI figures (fig5 & fig6)
python v2/generate_figures_v24.py
```

## 4. Full GPU Re-Execution (Colab L4 / Ampere+ GPU)

Public datasets (not redistributed here due to size/licensing):
- **XJTU-SY**: IEEE DataPort (`XJTU-SY_Bearing_Datasets`)
- **Ottawa Variable-Speed**: Mendeley Data (Huang & Baddour, 2018)
- **SEU Gearbox/Bearing**: Shao et al. (2019)
- **Paderborn (PU)**: KAT Chair, Paderborn University (Lessmeier et al., 2016)

Set environment variables `P9_XJTU_ROOT`, `P9_OTTAWA_ROOT`, `P9_SEU_ROOT`, `P9_PU_ROOT`, `P9_V2_OUT`, then run:

```bash
# Pre-specified Phases 1-5 (822 runs)
python -m v2.run_v2_suite --phase g1
python -m v2.run_v2_suite --phase dual_protocol --datasets xjtu_fwd ottawa seu
python -m v2.run_v2_suite --phase cross_arch --datasets xjtu_fwd ottawa --protocol per_arm_tuned
python -m v2.run_v2_suite --phase noise_ood --datasets xjtu_fwd ottawa --protocol per_arm_tuned
python -m v2.run_v2_suite --phase efficiency

# Revision controls (Tier 2 + v2.3 + v2.4 unified)
python -m v2.run_tier2_controls
python -m v2.run_v23_controls
python -m v2.run_v24_unified
```

## 5. Environment & Hardware Reference

- **GPU**: NVIDIA L4 (24 GB VRAM), CUDA 12.8 / 13.0, PyTorch `2.10.0+cu128`, `mamba-ssm==2.3.2.post1`, `causal-conv1d==1.7.0`
- **CPU (Single-Thread Latency Benchmark)**: Intel Core i9-11950H
- **License**: MIT (`LICENSE`)
