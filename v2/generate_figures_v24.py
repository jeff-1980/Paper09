"""Generate 600 DPI v2.4 figures from strictly unified U1-U4 results.

Outputs to manuscript/figures/ (and copies to Obsidian p9_v2_source/figures/ if present):
  - fig5_v24_unified_2x2.pdf / .png
  - fig6_v24_u3_u4_controls.pdf / .png
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG_DIR = ROOT / "manuscript" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OBS_FIG = Path(r"C:\Users\ThinkPad\Obsidian Vault\论文\论文9\p9_v2_source\figures")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GREY = "#7F7F7F"


def main() -> None:
    u = json.loads((RES / "v24_unified_summary.json").read_text(encoding="utf-8"))
    v23 = json.loads((RES / "v23_full_summary.json").read_text(encoding="utf-8"))

    # ── Figure 5: U1 Same-Trainer Schedule Isolation + U2 Unified 2x2 Resonant ─
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.15), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # Panel (a): U1 strictly same-trainer 85%-source schedule decomposition
    u1_map = {(x["dataset"], x["arm"]): x for x in u["U1_schedule"]}
    labels_a = ["50ep w0\n3e-4", "50ep w5\n3e-4", "150ep w0\n3e-4", "150ep w5\n3e-4", "150ep w5\n1e-3"]
    keys_a = ["ep50_w0_3e4", "ep50_w5_3e4", "ep150_w0_3e4", "ep150_w5_3e4", "ep150_w5_1e3"]
    xa = np.arange(len(labels_a))
    wa = 0.36
    ott_v = [u1_map[("ottawa_disjoint", "s4d")][k]["mean"] for k in keys_a]
    ott_s = [u1_map[("ottawa_disjoint", "s4d")][k]["sd"] for k in keys_a]
    xjt_v = [u1_map[("xjtu_fwd", "bm3_frozen_nogate")][k]["mean"] for k in keys_a]
    xjt_s = [u1_map[("xjtu_fwd", "bm3_frozen_nogate")][k]["sd"] for k in keys_a]

    b1 = ax1.bar(xa - wa / 2, ott_v, wa, yerr=ott_s, capsize=2.5, color=C_BLUE, edgecolor="black", linewidth=0.6, label="Ottawa −6 dB: S4D")
    b2 = ax1.bar(xa + wa / 2, xjt_v, wa, yerr=xjt_s, capsize=2.5, color=C_ORANGE, edgecolor="black", linewidth=0.6, label="XJTU-SY −6 dB: Frozen+NoGate")
    for bars, sds in ((b1, ott_s), (b2, xjt_s)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + sd + 1.4, f"{h:.1f}", ha="center", va="bottom", fontsize=6.6)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(labels_a)
    ax1.set_ylim(25, 114)
    ax1.set_ylabel("Target Test Macro-F1 (%)")
    ax1.set_title("(a) Same-Trainer Schedule Isolation (U1, 85% Source Split)", fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(frameon=False, loc="upper left")

    # Panel (b): U2 Single-Batch Unified Resonant-Impulse 2x2 + Multi-RF TCN + Band SES
    u2_2x2 = u["U2_2x2"]
    u2_b = {x["arm"]: x for x in u["U2_baselines"]}
    b_lbls = ["Sel+Gate\n(BM3)", "Frozen+Gate\n(CSG3)", "Sel+\nNoGate", "Frozen+\nNoGate", "TCN\n5.0 ms", "TCN\n16.7 ms", "TCN\n53.4 ms", "Band\nSES"]
    b_vals = [
        u2_2x2["bm3"]["mean"], u2_2x2["csg_ssm3"]["mean"], u2_2x2["sel_nogate"]["mean"], u2_2x2["frozen_nogate"]["mean"],
        u2_b["tcn_glu"]["test_f1"]["mean"], u2_b["tcn_glu_med"]["test_f1"]["mean"], u2_b["tcn_glu_wide"]["test_f1"]["mean"], u2_b["band_ses_mlp"]["test_f1"]["mean"],
    ]
    b_sds = [
        u2_2x2["bm3"]["sd"], u2_2x2["csg_ssm3"]["sd"], u2_2x2["sel_nogate"]["sd"], u2_2x2["frozen_nogate"]["sd"],
        u2_b["tcn_glu"]["test_f1"]["sd"], u2_b["tcn_glu_med"]["test_f1"]["sd"], u2_b["tcn_glu_wide"]["test_f1"]["sd"], u2_b["band_ses_mlp"]["test_f1"]["sd"],
    ]
    b_cols = [C_BLUE, C_GREEN, C_SKY, C_VERM, C_ORANGE, C_ORANGE, C_ORANGE, C_PURPLE]
    xb = np.arange(len(b_lbls))
    bars = ax2.bar(xb, b_vals, 0.65, yerr=b_sds, capsize=2.2, color=b_cols, edgecolor="black", linewidth=0.55)
    for bar, sd in zip(bars, b_sds):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + sd + 1.4, f"{h:.1f}", ha="center", va="bottom", fontsize=6.4)
    ax2.axvline(3.5, color="black", linestyle="--", linewidth=0.7, alpha=0.6)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(b_lbls, fontsize=7.0)
    ax2.set_ylim(25, 102)
    ax2.set_ylabel("Target Test Macro-F1 (%)")
    ax2.set_title("(b) Unified Resonant-Impulse 2×2 & Baselines (U2, I=−17.5 pp, p=.009)", fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        out_p = FIG_DIR / f"fig5_v24_unified_2x2.{ext}"
        fig.savefig(out_p, bbox_inches="tight", dpi=600)
        if OBS_FIG.exists():
            shutil.copy2(out_p, OBS_FIG / out_p.name)
    plt.close(fig)

    # ── Figure 6: U3 Shock-Alignment & Time-Shuffle + U4 PU Factor Matrix ─────
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 3.85))

    # Panel (a): U3 Shock-vs-Background ratio across layers L0..L3
    u3 = u["U3_alignment"]
    ls = u3["shock_vs_background_by_layer"]
    xl = np.arange(len(ls))
    wl = 0.25
    ax1.bar(xl - wl, [r["y_shock_to_bg_ratio"] for r in ls], wl, color=C_GREY, edgecolor="black", linewidth=0.5, label=r"$|y_{\mathrm{ssm}}|$")
    ax1.bar(xl, [r["g_shock_to_bg_ratio"] for r in ls], wl, color=C_SKY, edgecolor="black", linewidth=0.5, label=r"$|\mathrm{SiLU}(z)|$")
    ax1.bar(xl + wl, [r["prod_shock_to_bg_ratio"] for r in ls], wl, color=C_GREEN, edgecolor="black", linewidth=0.5, label=r"$|y\!\odot\!g|$")
    ax1.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    ax1.set_xticks(xl)
    ax1.set_xticklabels([f"Layer {i}" for i in range(len(ls))])
    ax1.set_ylim(0.65, 1.22)
    ax1.set_ylabel("Shock-Interval / Background Ratio")
    ax1.set_title("(a) External-Shock Activation Ratio (U3)", fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(frameon=False, loc="upper right", fontsize=7.0)

    # Panel (b): U3 Distribution-preserving time-shuffled gating drop
    s_lbls = ["Intact\nCSG-SSM3", "Time-Shuffled\nGate (5 perms)"]
    s_vals = [u3["intact_test_macro_f1"], u3["time_shuffled_mean"]]
    s_sds = [0.0, u3["time_shuffled_sd"]]
    bars_s = ax2.bar([0, 1], s_vals, 0.52, yerr=s_sds, capsize=3, color=[C_GREEN, C_VERM], edgecolor="black", linewidth=0.6)
    ax2.axhline(40.04, color="black", linestyle=":", linewidth=0.9, label="Majority-class baseline (40.0%)")
    for bar, v in zip(bars_s, s_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.annotate(f"Δ = {u3['delta_shuffled_minus_intact']:+.1f} pp", xy=(0.5, 55), ha="center", fontsize=8.0, fontweight="bold", color=C_VERM)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(s_lbls)
    ax2.set_ylim(20, 86)
    ax2.set_ylabel("Target Test Macro-F1 (%)")
    ax2.set_title("(b) Time-Shuffled Gating Perturbation (U3)", fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(frameon=False, loc="upper right", fontsize=6.6)

    # Panel (c): Complete Paderborn Factor Matrix (B5 + U4)
    b5 = {x["dataset"]: x for x in v23["B5_pu_factors"]}
    u4 = {(x["dataset"], x["arm"]): x["f1"] for x in u["U4_pu"]}
    pu_lbls = ["Same 1500 rpm\nArt → Real", "Same 1500 rpm\nReal → Real", "Same Real Brg.\n1500 → 900 rpm"]
    xpu = np.arange(3)
    wpu = 0.26
    csg_v = [b5["pu_same_speed_art2real"]["csg_ssm3"]["mean"], u4[("pu_same_speed_real2real", "bm3_frozen_all")]["mean"], b5["pu_same_bearing_speed"]["csg_ssm3"]["mean"]]
    csg_s = [b5["pu_same_speed_art2real"]["csg_ssm3"]["sd"], u4[("pu_same_speed_real2real", "bm3_frozen_all")]["sd"], b5["pu_same_bearing_speed"]["csg_ssm3"]["sd"]]
    ses_v = [b5["pu_same_speed_art2real"]["ses_mlp"]["mean"], u4[("pu_same_speed_real2real", "hilbert_ses_mlp")]["mean"], b5["pu_same_bearing_speed"]["ses_mlp"]["mean"]]
    ses_s = [b5["pu_same_speed_art2real"]["ses_mlp"]["sd"], u4[("pu_same_speed_real2real", "hilbert_ses_mlp")]["sd"], b5["pu_same_bearing_speed"]["ses_mlp"]["sd"]]
    ord_v = [np.nan, np.nan, u4[("pu_same_bearing_speed", "order_ses_mlp")]["mean"]]
    ord_s = [0.0, 0.0, u4[("pu_same_bearing_speed", "order_ses_mlp")]["sd"]]

    bp1 = ax3.bar(xpu - wpu, csg_v, wpu, yerr=csg_s, capsize=2, color=C_GREEN, edgecolor="black", linewidth=0.5, label="CSG-SSM3")
    bp2 = ax3.bar(xpu, ses_v, wpu, yerr=ses_s, capsize=2, color=C_PURPLE, edgecolor="black", linewidth=0.5, label="Hilbert SES-MLP")
    bp3 = ax3.bar([2 + wpu], [ord_v[2]], wpu, yerr=[ord_s[2]], capsize=2, color=C_ORANGE, edgecolor="black", linewidth=0.5, label="Resample + Pad SES")
    for bars, sds in ((bp1, csg_s), (bp2, ses_s)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + sd + 1.4, f"{h:.1f}", ha="center", va="bottom", fontsize=6.4)
    ax3.text(2 + wpu, ord_v[2] + ord_s[2] + 1.4, f"{ord_v[2]:.1f}", ha="center", va="bottom", fontsize=6.4)
    ax3.set_xticks(xpu)
    ax3.set_xticklabels(pu_lbls, fontsize=7.0)
    ax3.set_ylim(20, 98)
    ax3.set_ylabel("Target Test Macro-F1 (%) at 0 dB")
    ax3.set_title("(c) Paderborn Diagnostic Controls (B5+U4)", fontweight="bold")
    ax3.grid(axis="y", linestyle=":", alpha=0.45)
    ax3.legend(frameon=False, loc="upper left", fontsize=6.8)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        out_p = FIG_DIR / f"fig6_v24_u3_u4_controls.{ext}"
        fig.savefig(out_p, bbox_inches="tight", dpi=600)
        if OBS_FIG.exists():
            shutil.copy2(out_p, OBS_FIG / out_p.name)
    plt.close(fig)
    print("[OK] Generated fig5_v24_unified_2x2 and fig6_v24_u3_u4_controls (600 DPI PDF+PNG)")


if __name__ == "__main__":
    main()
