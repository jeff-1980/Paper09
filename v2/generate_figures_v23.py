"""Generate 600 DPI v2.3 figures for Paper 9 (MSSP Major Revision).

Outputs to manuscript/figures/:
  - fig5_v23_dynamics_2x2.pdf / .png  (B1 BudgetxWarmup + B3 2x2 SelectivityxGating Redundancy)
  - fig6_v23_probe_pu_rf.pdf / .png   (B3b Forward Gating Probe + B5 PU Double Dissociation & B4 Wide-RF TCN)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG_DIR = ROOT / "manuscript" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
})

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GREY = "#7F7F7F"


def main() -> None:
    d = json.loads((RES / "v23_full_summary.json").read_text(encoding="utf-8"))

    # ── Figure 5: B1 Controlled Dynamics + B3 2x2 Selectivity x Gating ────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel (a): B1b 2x2 Budget x Warmup + Proto B for Ottawa S4D & XJTU BM3-NoGate
    b1b = {(x["dataset"], x["arm"]): x for x in d["B1b_2x2"]}
    labels_a = ["50ep\nw=0\n(Proto A)", "50ep\nw=5", "150ep\nw=0", "150ep\nw=5", "150ep\nTuned LR\n(Proto B)"]
    keys_a = ["ep50_w0", "ep50_w5", "ep150_w0", "ep150_w5", "proto_b"]
    x_a = np.arange(len(labels_a))
    w_a = 0.36

    ott_s4d = [b1b[("ottawa_disjoint", "s4d")][k]["mean"] for k in keys_a]
    ott_s4d_sd = [b1b[("ottawa_disjoint", "s4d")][k]["sd"] for k in keys_a]
    xjtu_ng = [b1b[("xjtu_fwd", "bm3_frozen_nogate")][k]["mean"] for k in keys_a]
    xjtu_ng_sd = [b1b[("xjtu_fwd", "bm3_frozen_nogate")][k]["sd"] for k in keys_a]

    b_1 = ax1.bar(x_a - w_a / 2, ott_s4d, w_a, yerr=ott_s4d_sd, capsize=2.5, color=C_BLUE, edgecolor="black", linewidth=0.6, label="Ottawa −6 dB: S4D")
    b_2 = ax1.bar(x_a + w_a / 2, xjtu_ng, w_a, yerr=xjtu_ng_sd, capsize=2.5, color=C_ORANGE, edgecolor="black", linewidth=0.6, label="XJTU-SY −6 dB: BM3-NoGate")
    for bars, sds in ((b_1, ott_s4d_sd), (b_2, xjtu_ng_sd)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + sd + 1.4, f"{h:.1f}", ha="center", va="bottom", fontsize=6.6)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(labels_a)
    ax1.set_ylim(25, 114)
    ax1.set_ylabel("Target Test Macro-F1 (%)")
    ax1.set_title("(a) Budget vs. Warmup vs. Peak LR Disentanglement (B1)", fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(frameon=False, loc="upper left")

    # Panel (b): B3 Complete 2x2 Selectivity x Gating Redundancy
    b3 = d["B3_2x2"]
    cond_lbls = ["Ottawa\nAWGN −6 dB", "Ottawa\nPink+Imp −6 dB", "XJTU-SY\nAWGN −6 dB", "XJTU-SY\nResonant −6 dB"]
    x_b = np.arange(len(cond_lbls))
    w_b = 0.19
    series = [
        ("bm3", "Sel + Gate (BM3)", C_BLUE),
        ("csg_ssm3", "Frozen + Gate (CSG-SSM3)", C_GREEN),
        ("sel_nogate", "Sel + NoGate (New)", C_SKY),
        ("frozen_nogate", "Frozen + NoGate", C_VERM),
    ]
    for idx, (sk, slbl, col) in enumerate(series):
        vals = [row[sk]["mean"] for row in b3]
        sds = [row[sk]["sd"] for row in b3]
        offset = (idx - 1.5) * w_b
        bars = ax2.bar(x_b + offset, vals, w_b, yerr=sds, capsize=2.0, color=col, edgecolor="black", linewidth=0.5, label=slbl)
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + sd + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=6.2)

    ax2.set_xticks(x_b)
    ax2.set_xticklabels(cond_lbls)
    ax2.set_ylim(35, 118)
    ax2.set_ylabel("Target Test Macro-F1 (%)")
    ax2.set_title("(b) Complete 2×2 Selectivity × Gating Redundancy (B3)", fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(frameon=False, ncol=2, loc="upper right", fontsize=7.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_v23_dynamics_2x2.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_v23_dynamics_2x2.png", bbox_inches="tight", dpi=600)
    plt.close(fig)

    # ── Figure 6: B3b Forward Probe + B5 PU Double Dissociation + B4 Wide-RF TCN ─
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 3.8))

    # Panel (a): B3b Gating Crest-Factor & Std Probe on XJTU-SY CSG-SSM3
    probe_xjtu = d["B3_probe"]["xjtu_fwd"]["activations"]
    p_conds = ["clean", "awgn_-6dB", "resonant_-6dB"]
    p_lbls = ["Clean", "AWGN\n−6 dB", "Resonant\n−6 dB"]
    crest_y = [float(np.mean([l["y_ssm"]["crest"] for l in probe_xjtu[c]])) for c in p_conds]
    crest_p = [float(np.mean([l["gated_prod"]["crest"] for l in probe_xjtu[c]])) for c in p_conds]
    xp = np.arange(len(p_lbls))
    wp = 0.34
    ax1.bar(xp - wp / 2, crest_y, wp, color=C_GREY, edgecolor="black", linewidth=0.6, label=r"Pre-gate $y_{\mathrm{ssm}}$")
    ax1.bar(xp + wp / 2, crest_p, wp, color=C_GREEN, edgecolor="black", linewidth=0.6, label=r"Post-gate $y_{\mathrm{ssm}}\!\odot\!\mathrm{SiLU}(z)$")
    for i, (cy, cp) in enumerate(zip(crest_y, crest_p)):
        ax1.text(i - wp / 2, cy + 0.08, f"{cy:.2f}", ha="center", va="bottom", fontsize=7.0)
        ax1.text(i + wp / 2, cp + 0.08, f"{cp:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(p_lbls)
    ax1.set_ylim(0, 5.2)
    ax1.set_ylabel("Mean Activation Crest Factor (Peak / RMS)")
    ax1.set_title("(a) Gating Activation Probe (XJTU CSG-SSM3)", fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(frameon=False, loc="upper left")

    # Panel (b): B4a Wide-RF TCN (53.2 ms) vs Standard TCN (5 ms) vs CSG-SSM3
    b4a = d["B4a_wide_tcn"]
    n_lbls = ["AWGN\n−6 dB", "Pink+Imp\n−6 dB", "Resonant\n−6 dB"]
    xb4 = np.arange(len(n_lbls))
    wb4 = 0.25
    for idx, (k, lbl, col) in enumerate([
        ("tcn_std", "TCN-GLU (5 ms)", C_ORANGE),
        ("tcn_wide", "TCN-GLU-Wide (53.2 ms)", C_VERM),
        ("csg_ssm3", "CSG-SSM3", C_GREEN),
    ]):
        vals = [r[k]["mean"] for r in b4a]
        sds = [r[k]["sd"] for r in b4a]
        bars = ax2.bar(xb4 + (idx - 1) * wb4, vals, wb4, yerr=sds, capsize=2.0, color=col, edgecolor="black", linewidth=0.5, label=lbl)
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + sd + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=6.4)
    ax2.set_xticks(xb4)
    ax2.set_xticklabels(n_lbls)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Target Test Macro-F1 (%)")
    ax2.set_title("(b) Receptive-Field-Matched TCN Control (B4)", fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(frameon=False, loc="upper right", fontsize=6.9)

    # Panel (c): B5 PU Compound-Shift Double Dissociation
    b5 = d["B5_pu_factors"]
    pu_lbls = ["Same Speed (1500 rpm)\nArtificial → Real", "Same Real Bearings\n1500 → 900 rpm (−40%)"]
    xpu = np.arange(len(pu_lbls))
    wpu = 0.34
    csg_pu = [r["csg_ssm3"]["mean"] for r in b5]
    csg_pu_sd = [r["csg_ssm3"]["sd"] for r in b5]
    ses_pu = [r["ses_mlp"]["mean"] for r in b5]
    ses_pu_sd = [r["ses_mlp"]["sd"] for r in b5]
    b_p1 = ax3.bar(xpu - wpu / 2, csg_pu, wpu, yerr=csg_pu_sd, capsize=2.5, color=C_GREEN, edgecolor="black", linewidth=0.6, label="CSG-SSM3 (End-to-End)")
    b_p2 = ax3.bar(xpu + wpu / 2, ses_pu, wpu, yerr=ses_pu_sd, capsize=2.5, color=C_PURPLE, edgecolor="black", linewidth=0.6, label="Hilbert SES-MLP")
    for bars, sds in ((b_p1, csg_pu_sd), (b_p2, ses_pu_sd)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + sd + 1.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax3.set_xticks(xpu)
    ax3.set_xticklabels(pu_lbls)
    ax3.set_ylim(20, 100)
    ax3.set_ylabel("Target Test Macro-F1 (%) at 0 dB AWGN")
    ax3.set_title("(c) Paderborn Double Dissociation (B5)", fontweight="bold")
    ax3.grid(axis="y", linestyle=":", alpha=0.45)
    ax3.legend(frameon=False, loc="upper left", fontsize=7.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_v23_probe_pu_rf.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig6_v23_probe_pu_rf.png", bbox_inches="tight", dpi=600)
    plt.close(fig)
    print("[OK] Generated fig5_v23_dynamics_2x2 and fig6_v23_probe_pu_rf (600 DPI PDF+PNG)")


if __name__ == "__main__":
    main()
