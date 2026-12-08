"""Generate 4 publication-grade 600 DPI figures (PDF + PNG) for Paper 9 v2.

Reads exclusively from results/v2_master_summary.json and raw Phase 2 JSONL
(for exact epoch trajectories). Uses Nature / Okabe-Ito colorblind-safe palette.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT_DIR = Path(__file__).resolve().parents[1] / "manuscript" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Nature / Okabe-Ito publication styling
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 150,
})

# Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GOLD = "#E69F00"
C_GRAY = "#555555"


def load_data():
    summary = json.loads((RES / "v2_master_summary.json").read_text(encoding="utf-8"))
    p2_raw = [
        json.loads(line)
        for line in (RES / "phase2_dual_protocol.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return summary, p2_raw


def fig1_dual_protocol(summary: dict, p2_raw: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel a: Dumbbell comparison of Protocol A (50 ep) vs Protocol B (150 ep tuned) at -6 dB
    ax = axes[0]
    datasets = [
        ("ottawa_disjoint", "Ottawa (-6 dB)"),
        ("seu_cross_speed", "SEU (-6 dB)"),
        ("xjtu_fwd", "XJTU (-6 dB)"),
    ]
    arms = [
        ("bm3", "BM3 (Full)"),
        ("bm3_frozen_all", "CSG-SSM3"),
        ("bm3_frozen_nogate", "BM3-NoGate"),
        ("s4d", "S4D"),
    ]
    y_positions = []
    y_labels = []
    y = 0.0
    group_centers = []
    for ds_key, ds_lbl in datasets:
        start_y = y
        for arm_key, arm_lbl in arms:
            ka = f"{ds_key}|common_recipe|-6.0dB|{arm_key}"
            kb = f"{ds_key}|per_arm_tuned|-6.0dB|{arm_key}"
            ma = summary["phase2"][ka]["mean"]
            mb = summary["phase2"][kb]["mean"]
            delta = mb - ma
            color = C_GREEN if delta >= 5.0 else (C_ORANGE if delta <= -1.0 else C_GRAY)
            ax.plot([ma, mb], [y, y], color=color, lw=2.0, alpha=0.85, zorder=2)
            ax.scatter([ma], [y], color="white", edgecolor=C_BLUE, s=48, lw=1.5, zorder=3,
                       label="Protocol A (50 ep common)" if y == 0 else None)
            ax.scatter([mb], [y], color=C_ORANGE, edgecolor="black", lw=0.6, s=52, zorder=4,
                       label="Protocol B (150 ep tuned)" if y == 0 else None)
            if abs(delta) >= 8.0:
                tx = max(ma, mb) + 2.0
                if tx > 93:
                    tx = min(ma, mb) - 2.0
                    ha = "right"
                else:
                    ha = "left"
                ax.text(tx, y, f"{delta:+.1f} pp", va="center", ha=ha, fontsize=7.5,
                        fontweight="bold", color=color)
            y_positions.append(y)
            y_labels.append(arm_lbl)
            y += 1.0
        group_centers.append((0.5 * (start_y + y - 1.0), ds_lbl))
        y += 0.85

    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels)
    ax.invert_yaxis()
    ax.set_xlim(10, 112)
    ax.set_xlabel("Test Macro-F1 (%)")
    ax.set_title("a  Protocol A (50 ep) vs. Protocol B (150 ep tuned) at -6 dB", loc="left", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    # Add dataset dividers & right-side group tags
    ax.axhline(3.9, color="#cccccc", lw=0.8, ls="-")
    ax.axhline(8.75, color="#cccccc", lw=0.8, ls="-")
    for gy, glbl in group_centers:
        ax.text(110.8, gy + 0.5, glbl, va="center", ha="right", fontsize=7.6, fontweight="bold",
                color="#222222", bbox=dict(boxstyle="round,pad=0.22", fc="#f4f4f4", ec="#cccccc", lw=0.6))
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#cccccc")

    # Panel b: Validation Macro-F1 convergence trajectories (Protocol B, 150 ep) on XJTU -6 dB
    ax2 = axes[1]
    arm_styles = [
        ("bm3", "BM3 (Full)", C_BLUE, "-"),
        ("bm3_frozen_all", "CSG-SSM3", C_GREEN, "-"),
        ("bm3_frozen_nogate", "BM3-NoGate", C_ORANGE, "--"),
        ("s4d", "S4D", C_PURPLE, "-."),
    ]
    for arm_key, arm_lbl, col, ls in arm_styles:
        rows = [
            r for r in p2_raw
            if r["dataset"] == "xjtu_fwd"
            and r["protocol"] == "per_arm_tuned"
            and float(r["eval_snr_db"]) == -6.0
            and r["arm"] == arm_key
        ]
        epochs = [pt["epoch"] for pt in rows[0]["val_curve"]]
        curves = np.array([[pt["val_macro_f1"] for pt in r["val_curve"]] for r in rows])
        mean_c = curves.mean(axis=0)
        sd_c = curves.std(axis=0, ddof=1)
        ax2.plot(epochs, mean_c, color=col, ls=ls, lw=1.9, label=arm_lbl)
        ax2.fill_between(epochs, mean_c - sd_c, np.minimum(100, mean_c + sd_c), color=col, alpha=0.14)

    ax2.axvline(50, color="#333333", lw=1.1, ls=":")
    ax2.text(52.5, 58, "Protocol A\ntruncation\n(epoch 50)", fontsize=7.5, color="#333333", va="bottom")
    ax2.set_xlim(5, 150)
    ax2.set_ylim(45, 102)
    ax2.set_xlabel("Training Epoch (Protocol B, XJTU -6 dB)")
    ax2.set_ylabel("Source Validation Macro-F1 (%)")
    ax2.set_title("b  Convergence trajectories expose 50-ep artifact", loc="left", pad=8)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#cccccc")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig1_dual_protocol.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig1_dual_protocol.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig2_cross_arch_forest(summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=False)
    c_map = summary["phase3_paired_contrasts"]

    # Panel a: Selectivity effect (Frozen - Full) across Mamba-1, Mamba-2, Mamba-3
    ax = axes[0]
    sel_items = [
        ("Ottawa -6 dB | Mamba-1", "ottawa_disjoint|-6.0dB|m1_frozen_minus_full", C_BLUE),
        ("Ottawa -6 dB | Mamba-2", "ottawa_disjoint|-6.0dB|m2_frozen_minus_full", C_BLUE),
        ("Ottawa -6 dB | Mamba-3 (BM3)", "ottawa_disjoint|-6.0dB|m3_frozen_minus_full", C_BLUE),
        ("XJTU 0 dB | Mamba-1", "xjtu_fwd|+0.0dB|m1_frozen_minus_full", C_GREEN),
        ("XJTU 0 dB | Mamba-2", "xjtu_fwd|+0.0dB|m2_frozen_minus_full", C_GREEN),
        ("XJTU 0 dB | Mamba-3 (BM3)", "xjtu_fwd|+0.0dB|m3_frozen_minus_full", C_GREEN),
        ("XJTU -6 dB | Mamba-1", "xjtu_fwd|-6.0dB|m1_frozen_minus_full", C_ORANGE),
        ("XJTU -6 dB | Mamba-2", "xjtu_fwd|-6.0dB|m2_frozen_minus_full", C_ORANGE),
        ("XJTU -6 dB | Mamba-3 (BM3)", "xjtu_fwd|-6.0dB|m3_frozen_minus_full", C_ORANGE),
    ]
    ys = np.arange(len(sel_items))
    ax.axvline(0.0, color="#222222", lw=1.0, ls="--")
    ax.axvspan(0, 22, color="#e8f5e9", alpha=0.35, zorder=0)
    for i, (lbl, key, col) in enumerate(sel_items):
        d = c_map[key]
        ax.errorbar(
            d["delta_mean"], i,
            xerr=[[d["delta_mean"] - d["ci95_lo"]], [d["ci95_hi"] - d["delta_mean"]]],
            fmt="o", color=col, ecolor=col, elinewidth=1.6, capsize=3.5, ms=5.5, zorder=3
        )
        txt = f"{d['delta_mean']:+.2f}"
        offset = 0.8 if d["delta_mean"] >= 0 else -0.8
        ha = "left" if d["delta_mean"] >= 0 else "right"
        x_pos = d["ci95_hi"] + 0.5 if d["delta_mean"] >= 0 else d["ci95_lo"] - 0.5
        ax.text(x_pos, i, txt, va="center", ha=ha, fontsize=7.5, color="#111111")

    ax.set_yticks(ys)
    ax.set_yticklabels([x[0] for x in sel_items])
    ax.invert_yaxis()
    ax.set_xlim(-17.5, 22.5)
    ax.set_xlabel(r"Paired $\Delta$ Macro-F1: Frozen $-$ Full (pp, 95% CI)")
    ax.set_title("a  Freezing selectivity matches or improves SSMs", loc="left", pad=8)
    ax.axhline(2.5, color="#cccccc", lw=0.7)
    ax.axhline(5.5, color="#cccccc", lw=0.7)
    ax.grid(axis="x", linestyle=":", alpha=0.4)

    # Panel b: Gating ablation (NoGate - Gated & Add - Gated) at -6 dB across all 4 families
    ax2 = axes[1]
    gate_items = [
        ("Ottawa -6 dB | Mamba-1", "ottawa_disjoint|-6.0dB|m1_nogate_minus_frozen", "ottawa_disjoint|-6.0dB|m1_add_minus_frozen"),
        ("Ottawa -6 dB | Mamba-2", "ottawa_disjoint|-6.0dB|m2_nogate_minus_frozen", "ottawa_disjoint|-6.0dB|m2_add_minus_frozen"),
        ("Ottawa -6 dB | Mamba-3 (BM3)", "ottawa_disjoint|-6.0dB|m3_nogate_minus_frozen", "ottawa_disjoint|-6.0dB|m3_add_minus_frozen"),
        ("Ottawa -6 dB | TCN (Non-SSM)", "ottawa_disjoint|-6.0dB|tcn_nogate_minus_glu", "ottawa_disjoint|-6.0dB|tcn_add_minus_glu"),
        ("XJTU -6 dB | Mamba-1", "xjtu_fwd|-6.0dB|m1_nogate_minus_frozen", "xjtu_fwd|-6.0dB|m1_add_minus_frozen"),
        ("XJTU -6 dB | Mamba-2", "xjtu_fwd|-6.0dB|m2_nogate_minus_frozen", "xjtu_fwd|-6.0dB|m2_add_minus_frozen"),
        ("XJTU -6 dB | Mamba-3 (BM3)", "xjtu_fwd|-6.0dB|m3_nogate_minus_frozen", "xjtu_fwd|-6.0dB|m3_add_minus_frozen"),
        ("XJTU -6 dB | TCN (Non-SSM)", "xjtu_fwd|-6.0dB|tcn_nogate_minus_glu", "xjtu_fwd|-6.0dB|tcn_add_minus_glu"),
    ]
    ys2 = np.arange(len(gate_items))
    ax2.axvline(0.0, color="#222222", lw=1.0, ls="--")
    ax2.axvspan(0, 16.5, color="#fff3e0", alpha=0.45, zorder=0)
    for i, (lbl, k_ng, k_add) in enumerate(gate_items):
        d_ng = c_map[k_ng]
        d_add = c_map[k_add]
        ax2.errorbar(
            d_ng["delta_mean"], i - 0.14,
            xerr=[[d_ng["delta_mean"] - d_ng["ci95_lo"]], [d_ng["ci95_hi"] - d_ng["delta_mean"]]],
            fmt="s", color=C_ORANGE, ecolor=C_ORANGE, elinewidth=1.4, capsize=3.0, ms=4.8,
            label="NoGate − Mult. Gate" if i == 0 else None, zorder=3
        )
        ax2.errorbar(
            d_add["delta_mean"], i + 0.14,
            xerr=[[d_add["delta_mean"] - d_add["ci95_lo"]], [d_add["ci95_hi"] - d_add["delta_mean"]]],
            fmt="^", color=C_PURPLE, ecolor=C_PURPLE, elinewidth=1.4, capsize=3.0, ms=5.0,
            label="Additive − Mult. Gate" if i == 0 else None, zorder=3
        )
        if i >= 4:
            ax2.text(max(d_ng["ci95_hi"], d_add["ci95_hi"]) + 0.6, i,
                     f"+{d_ng['delta_mean']:.1f}/+{d_add['delta_mean']:.1f}",
                     va="center", ha="left", fontsize=7.2, fontweight="bold", color="#b03a00")
        elif i == 2:
            ax2.text(min(d_ng["ci95_lo"], d_add["ci95_lo"]) - 0.8, i, "-22.6/-23.3", va="center", ha="right",
                     fontsize=7.2, fontweight="bold", color="#b03a00")

    ax2.set_yticks(ys2)
    ax2.set_yticklabels([x[0] for x in gate_items])
    ax2.invert_yaxis()
    ax2.set_xlim(-39.5, 19.5)
    ax2.set_xlabel(r"Paired $\Delta$ Macro-F1 vs. Multiplicative Gate (pp, 95% CI)")
    ax2.set_title("b  4/4 architectures reverse under stationary -6 dB", loc="left", pad=8)
    ax2.axhline(3.5, color="#aaaaaa", lw=0.9)
    ax2.grid(axis="x", linestyle=":", alpha=0.4)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, edgecolor="#cccccc")

    fig.tight_layout(w_pad=2.4)
    fig.savefig(OUT_DIR / "fig2_cross_arch_forest.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_cross_arch_forest.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig3_ood_noise_matrix(summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=True)
    arms = [
        ("bm3", "BM3 (Full)"),
        ("bm3_frozen_all", "CSG-SSM3"),
        ("bm3_frozen_nogate", "BM3-NoGate"),
        ("mamba2", "Mamba-2"),
        ("mamba2_frozen", "CSG-SSM2"),
        ("s4d", "S4D"),
        ("tcn_glu", "TCN-GLU"),
    ]
    regimes = [
        ("pink_impulsive(-6.0)->pink_impulsive(-6.0)", "Matched\nPink+Imp\n(-6 dB)"),
        ("awgn(0.0)->pink_impulsive(-4.0)", "OOD Cross\nAWGN→Pink\n(-4 dB)"),
        ("awgn(0.0)->awgn(-6.0)", "OOD SNR\n0→-6 dB\nAWGN"),
        ("awgn(None)->awgn(-8.0)", "OOD SNR\nMix→-8 dB\nAWGN"),
    ]
    datasets = [
        ("ottawa_disjoint", "a  Ottawa Variable-Speed Cross-Profile (3-class, 3 brg.)"),
        ("xjtu_fwd", "b  XJTU-SY Cross-Condition Bearing-Disjoint (2-class, 4→4 brg.)"),
    ]

    for ax, (ds, title) in zip(axes, datasets):
        mat = np.zeros((len(arms), len(regimes)))
        sds = np.zeros_like(mat)
        for i, (ak, _) in enumerate(arms):
            for j, (rk, _) in enumerate(regimes):
                d = summary["phase4"][f"{ds}|{rk}|{ak}"]
                mat[i, j] = d["mean"]
                sds[i, j] = d["sd"]

        im = ax.imshow(mat, cmap="YlGnBu", vmin=15, vmax=100, aspect="auto")
        for i in range(len(arms)):
            for j in range(len(regimes)):
                val = mat[i, j]
                sd = sds[i, j]
                txt_col = "white" if val >= 68 else "#111111"
                is_best = (val == np.max(mat[:, j]))
                weight = "bold" if is_best else "normal"
                ax.text(j, i, f"{val:.1f}\n(±{sd:.1f})", ha="center", va="center",
                        fontsize=7.3, color=txt_col, fontweight=weight)
                if is_best:
                    rect = plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96,
                                         fill=False, edgecolor="#D55E00", lw=1.8)
                    ax.add_patch(rect)

        ax.set_xticks(range(len(regimes)))
        ax.set_xticklabels([r[1] for r in regimes], fontsize=7.8)
        ax.set_yticks(range(len(arms)))
        ax.set_yticklabels([a[1] for a in arms], fontsize=8.2)
        ax.set_title(title, loc="left", pad=8)

    cbar_ax = fig.add_axes([0.915, 0.16, 0.018, 0.72])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Test Macro-F1 (%)", fontsize=8.5)
    fig.subplots_adjust(left=0.10, right=0.895, top=0.88, bottom=0.16, wspace=0.07)
    fig.savefig(OUT_DIR / "fig3_ood_noise_matrix.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig3_ood_noise_matrix.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig4_csg_pareto(summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    eff = {row["arm"]: row for row in summary["phase5_efficiency"]}

    # Compute aggregate severe-noise Macro-F1 across 4 matched severe-noise cells:
    # Ottawa AWGN -6 dB, XJTU AWGN -6 dB, Ottawa Pink+Imp -6 dB, XJTU Pink+Imp -6 dB
    # (For Mamba-1 which wasn't in Phase 4, use its mean of Ottawa -6 dB & XJTU -6 dB AWGN and mark clearly)
    def get_f1(arm: str) -> tuple[float, float]:
        # (AWGN -6 dB mean across Ottawa & XJTU, All-4 matched -6 dB mean if available)
        if arm in ("bm3", "bm3_frozen_all", "s4d"):
            o_awgn = summary["phase2"][f"ottawa_disjoint|per_arm_tuned|-6.0dB|{arm}"]["mean"]
            x_awgn = summary["phase2"][f"xjtu_fwd|per_arm_tuned|-6.0dB|{arm}"]["mean"]
        else:
            o_awgn = summary["phase3"][f"ottawa_disjoint|-6.0dB|{arm}"]["mean"]
            x_awgn = summary["phase3"][f"xjtu_fwd|-6.0dB|{arm}"]["mean"]
        awgn_mean = 0.5 * (o_awgn + x_awgn)
        pk_o = summary["phase4"].get(f"ottawa_disjoint|pink_impulsive(-6.0)->pink_impulsive(-6.0)|{arm}")
        pk_x = summary["phase4"].get(f"xjtu_fwd|pink_impulsive(-6.0)->pink_impulsive(-6.0)|{arm}")
        if pk_o and pk_x:
            all4 = 0.25 * (o_awgn + x_awgn + pk_o["mean"] + pk_x["mean"])
        else:
            all4 = awgn_mean
        return awgn_mean, all4

    meta = [
        ("bm3", "BM3", C_BLUE, "o", (-6, -15)),
        ("bm3_frozen_all", "CSG-SSM3 (-42%)", C_GREEN, "*", (8, 4)),
        ("mamba2", "Mamba-2", C_SKY, "o", (7, -10)),
        ("mamba2_frozen", "CSG-SSM2 (-25%)", C_GREEN, "D", (-4, 9)),
        ("mamba1", "Mamba-1", C_GOLD, "o", (7, 4)),
        ("mamba1_frozen", "CSG-SSM1 (-15%)", C_GOLD, "D", (-10, -15)),
        ("s4d", "S4D (CPU ok)", C_PURPLE, "s", (7, 3)),
        ("tcn_glu", "TCN-GLU (CPU ok)", C_ORANGE, "^", (-16, 9)),
    ]

    # Panel a: Params (k) vs Mean AWGN -6 dB Macro-F1 (all 8 arms on identical 2-dataset metric)
    ax = axes[0]
    coords = {}
    for arm, lbl, col, mk, offset in meta:
        p_k = eff[arm]["n_params"] / 1000.0
        awgn_m, _ = get_f1(arm)
        coords[arm] = (p_k, awgn_m)
        sz = 130 if mk == "*" else 62
        ax.scatter(p_k, awgn_m, c=col, marker=mk, s=sz, edgecolor="black", lw=0.7, zorder=4)
        ax.annotate(lbl, (p_k, awgn_m), xytext=offset, textcoords="offset points",
                    fontsize=7.6, fontweight="bold" if "CSG" in lbl else "normal", color="#111111")

    # Arrows: Full -> Frozen
    for src, dst in [("bm3", "bm3_frozen_all"), ("mamba2", "mamba2_frozen"), ("mamba1", "mamba1_frozen")]:
        x0, y0 = coords[src]
        x1, y1 = coords[dst]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color="#444444", lw=1.2, ls="--", shrinkA=6, shrinkB=7))

    ax.set_xlabel("Trainable Parameters (thousands)")
    ax.set_ylabel("Mean -6 dB AWGN Macro-F1 (Ottawa & XJTU, %)")
    ax.set_title("a  Parameter–robustness Pareto frontier", loc="left", pad=8)
    ax.set_xlim(92, 192)
    ax.set_ylim(74, 93.5)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel b: Batch-64 GPU latency vs 4-condition severe-noise Macro-F1 (AWGN + Pink+Impulsive, 7 arms)
    ax2 = axes[1]
    meta_b = [
        ("bm3", "BM3\n(324 MiB)", C_BLUE, "o", (-26, -24)),
        ("bm3_frozen_all", "CSG-SSM3\n(269 MiB)", C_GREEN, "*", (-56, 6)),
        ("mamba2", "Mamba-2 (319 MiB)", C_SKY, "o", (12, -4)),
        ("mamba2_frozen", "CSG-SSM2\n(269 MiB)", C_GREEN, "D", (10, 6)),
        ("s4d", "S4D (203 MiB, CPU)", C_PURPLE, "s", (10, -14)),
        ("tcn_glu", "TCN-GLU\n(203 MiB, CPU 11.5 ms)", C_ORANGE, "^", (92, 46)),
    ]
    for arm, lbl, col, mk, offset in meta_b:
        lat = eff[arm]["gpu_ms_per_win_b64"]
        vram = eff[arm]["gpu_peak_mib_b64"]
        _, all4 = get_f1(arm)
        sz = (vram / 200.0) ** 2 * 55
        if mk == "*":
            sz *= 1.35
        ax2.scatter(lat, all4, c=col, marker=mk, s=sz, edgecolor="black", lw=0.7, alpha=0.9, zorder=4)
        ap = dict(arrowstyle="-", color="#777777", lw=0.7) if arm == "tcn_glu" else None
        ax2.annotate(lbl, (lat, all4), xytext=offset, textcoords="offset points",
                     arrowprops=ap,
                     fontsize=7.4, fontweight="bold" if "CSG" in lbl else "normal", color="#111111")

    ax2.set_xlabel("GPU Inference Latency at Batch=64 (ms / 2048-pt window)")
    ax2.set_ylabel("4-Condition Severe-Noise Macro-F1 (AWGN + Pink+Imp, %)")
    ax2.set_title("b  Latency, VRAM & severe-noise robustness trade-off", loc="left", pad=8)
    ax2.set_xlim(0.0, 4.1)
    ax2.set_ylim(75, 92)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig4_csg_pareto.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig4_csg_pareto.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    summary, p2_raw = load_data()
    fig1_dual_protocol(summary, p2_raw)
    fig2_cross_arch_forest(summary)
    fig3_ood_noise_matrix(summary)
    fig4_csg_pareto(summary)
    print(f"[OK] Saved 4 PDF + 600 DPI PNG figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
