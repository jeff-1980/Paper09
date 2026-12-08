"""Phase 6 Master Statistical Analysis for Paper 9 v2.

Reads all Phase 1-5 outputs from results/, verifies cell integrity,
computes paired-seed statistics (mean, SD, 95% t-CI, paired t-test),
per-bearing breakdowns, and writes results/v2_master_summary.json & .md.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def mean_sd_ci(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "ci95_half": round(t_crit * se, 4),
        "ci95_lo": round(mean - t_crit * se, 4),
        "ci95_hi": round(mean + t_crit * se, 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def paired_diff_stats(a_by_seed: dict[int, float], b_by_seed: dict[int, float]) -> dict[str, Any]:
    seeds = sorted(set(a_by_seed.keys()) & set(b_by_seed.keys()))
    diffs = np.asarray([a_by_seed[s] - b_by_seed[s] for s in seeds], dtype=float)
    n = len(diffs)
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    if n > 1 and sd_d > 1e-12:
        t_stat, p_val = stats.ttest_rel(
            [a_by_seed[s] for s in seeds], [b_by_seed[s] for s in seeds]
        )
        t_stat, p_val = float(t_stat), float(p_val)
    else:
        t_stat, p_val = 0.0, 1.0
    return {
        "n_pairs": n,
        "delta_mean": round(mean_d, 4),
        "delta_sd": round(sd_d, 4),
        "ci95_lo": round(mean_d - t_crit * se_d, 4),
        "ci95_hi": round(mean_d + t_crit * se_d, 4),
        "t_stat": round(t_stat, 4),
        "p_val": round(p_val, 6),
        "all_positive": bool(np.all(diffs > 0)),
        "all_negative": bool(np.all(diffs < 0)),
    }


def main() -> None:
    p1_audit = json.loads((RES / "phase1_g1_audit.json").read_text(encoding="utf-8"))
    p1_smoke = load_jsonl(RES / "phase1_g1_smoke.jsonl")
    p2 = load_jsonl(RES / "phase2_dual_protocol.jsonl")
    p3 = load_jsonl(RES / "phase3_cross_arch.jsonl")
    p4 = load_jsonl(RES / "phase4_noise_ood.jsonl")
    p5 = json.loads((RES / "phase5_efficiency.json").read_text(encoding="utf-8"))

    summary: dict[str, Any] = {
        "counts": {
            "phase1_smoke": len(p1_smoke),
            "phase2_dual_protocol": len(p2),
            "phase3_cross_arch": len(p3),
            "phase4_noise_ood": len(p4),
            "phase5_efficiency": len(p5),
        },
        "phase1_audit": p1_audit,
        "phase2": {},
        "phase2_paired_contrasts": {},
        "phase3": {},
        "phase3_paired_contrasts": {},
        "phase4": {},
        "phase4_paired_contrasts": {},
        "phase5_efficiency": p5,
    }

    # --- Phase 2: Dual Protocol ---
    p2_groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in p2:
        k = (r["dataset"], r["protocol"], float(r["eval_snr_db"]), r["arm"])
        p2_groups[k].append(r)

    p2_seed_map: dict[tuple, dict[int, float]] = {}
    for (ds, proto, snr, arm), rows in sorted(p2_groups.items()):
        f1s = [r["final_test_macro_f1"] for r in rows]
        losses = [r["final_train_loss"] for r in rows]
        lrs = sorted(set(r["lr"] for r in rows))
        p2_seed_map[(ds, proto, snr, arm)] = {r["seed"]: r["final_test_macro_f1"] for r in rows}
        # Per-bearing means
        pb_acc = defaultdict(list)
        for r in rows:
            for b, info in (r.get("per_bearing") or {}).items():
                pb_acc[b].append(info["acc_pct"])
        key_str = f"{ds}|{proto}|{snr:+.1f}dB|{arm}"
        summary["phase2"][key_str] = {
            **mean_sd_ci(f1s),
            "train_loss_mean": round(float(np.mean(losses)), 5),
            "lrs": lrs,
            "per_bearing_mean": {b: round(float(np.mean(v)), 2) for b, v in sorted(pb_acc.items())},
        }

    # Phase 2 key contrasts
    for ds in ("ottawa_disjoint", "seu_cross_speed", "xjtu_fwd"):
        for snr in (0.0, -6.0):
            # Protocol B vs A for each arm
            for arm in ("bm3", "bm3_frozen_all", "bm3_frozen_nogate", "bm3_frozen_add", "s4d"):
                ka = (ds, "common_recipe", snr, arm)
                kb = (ds, "per_arm_tuned", snr, arm)
                if ka in p2_seed_map and kb in p2_seed_map:
                    summary["phase2_paired_contrasts"][f"{ds}|{snr:+.1f}dB|{arm}|B_minus_A"] = paired_diff_stats(
                        p2_seed_map[kb], p2_seed_map[ka]
                    )
            # Within-protocol mechanistic contrasts
            for proto in ("common_recipe", "per_arm_tuned"):
                pairs = [
                    ("frozen_minus_full", "bm3_frozen_all", "bm3"),
                    ("nogate_minus_frozen", "bm3_frozen_nogate", "bm3_frozen_all"),
                    ("add_minus_frozen", "bm3_frozen_add", "bm3_frozen_all"),
                    ("s4d_minus_bm3", "s4d", "bm3"),
                    ("s4d_minus_frozen", "s4d", "bm3_frozen_all"),
                ]
                for label, a_arm, b_arm in pairs:
                    ka = (ds, proto, snr, a_arm)
                    kb = (ds, proto, snr, b_arm)
                    if ka in p2_seed_map and kb in p2_seed_map:
                        summary["phase2_paired_contrasts"][f"{ds}|{proto}|{snr:+.1f}dB|{label}"] = paired_diff_stats(
                            p2_seed_map[ka], p2_seed_map[kb]
                        )

    # --- Phase 3: Cross-Architecture (combined with Phase 2 BM3/S4D per_arm_tuned) ---
    p3_groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in p3:
        k = (r["dataset"], float(r["eval_snr_db"]), r["arm"])
        p3_groups[k].append(r)

    p3_seed_map: dict[tuple, dict[int, float]] = {}
    for (ds, snr, arm), rows in sorted(p3_groups.items()):
        f1s = [r["final_test_macro_f1"] for r in rows]
        p3_seed_map[(ds, snr, arm)] = {r["seed"]: r["final_test_macro_f1"] for r in rows}
        summary["phase3"][f"{ds}|{snr:+.1f}dB|{arm}"] = {
            **mean_sd_ci(f1s),
            "n_params": rows[0]["n_params"],
            "train_loss_mean": round(float(np.mean([r["final_train_loss"] for r in rows])), 5),
        }

    # Add Phase 2 per_arm_tuned BM3/S4D into p3_seed_map for unified cross-arch contrasts
    for (ds, proto, snr, arm), smap in p2_seed_map.items():
        if proto == "per_arm_tuned" and ds in ("ottawa_disjoint", "xjtu_fwd"):
            p3_seed_map[(ds, snr, arm)] = smap

    for ds in ("ottawa_disjoint", "xjtu_fwd"):
        for snr in (0.0, -6.0):
            contrasts = [
                ("m1_frozen_minus_full", "mamba1_frozen", "mamba1"),
                ("m1_nogate_minus_frozen", "mamba1_frozen_nogate", "mamba1_frozen"),
                ("m1_add_minus_frozen", "mamba1_frozen_add", "mamba1_frozen"),
                ("m2_frozen_minus_full", "mamba2_frozen", "mamba2"),
                ("m2_nogate_minus_frozen", "mamba2_frozen_nogate", "mamba2_frozen"),
                ("m2_add_minus_frozen", "mamba2_frozen_add", "mamba2_frozen"),
                ("m3_frozen_minus_full", "bm3_frozen_all", "bm3"),
                ("m3_nogate_minus_frozen", "bm3_frozen_nogate", "bm3_frozen_all"),
                ("m3_add_minus_frozen", "bm3_frozen_add", "bm3_frozen_all"),
                ("tcn_nogate_minus_glu", "tcn_nogate", "tcn_glu"),
                ("tcn_add_minus_glu", "tcn_add", "tcn_glu"),
            ]
            for label, a_arm, b_arm in contrasts:
                ka, kb = (ds, snr, a_arm), (ds, snr, b_arm)
                if ka in p3_seed_map and kb in p3_seed_map:
                    summary["phase3_paired_contrasts"][f"{ds}|{snr:+.1f}dB|{label}"] = paired_diff_stats(
                        p3_seed_map[ka], p3_seed_map[kb]
                    )

    # --- Phase 4: Noise OOD ---
    p4_groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in p4:
        regime = f"{r['train_noise_type']}({r['train_snr_db']})->{r['eval_noise_type']}({r['eval_snr_db']})"
        k = (r["dataset"], regime, r["arm"])
        p4_groups[k].append(r)

    p4_seed_map: dict[tuple, dict[int, float]] = {}
    for (ds, regime, arm), rows in sorted(p4_groups.items()):
        f1s = [r["final_test_macro_f1"] for r in rows]
        p4_seed_map[(ds, regime, arm)] = {r["seed"]: r["final_test_macro_f1"] for r in rows}
        summary["phase4"][f"{ds}|{regime}|{arm}"] = {
            **mean_sd_ci(f1s),
            "train_loss_mean": round(float(np.mean([r["final_train_loss"] for r in rows])), 5),
        }

    regimes_seen = sorted(set(k[1] for k in p4_seed_map.keys()))
    for ds in ("ottawa_disjoint", "xjtu_fwd"):
        for reg in regimes_seen:
            for label, a_arm, b_arm in [
                ("bm3_frozen_minus_full", "bm3_frozen_all", "bm3"),
                ("bm3_nogate_minus_frozen", "bm3_frozen_nogate", "bm3_frozen_all"),
                ("m2_frozen_minus_full", "mamba2_frozen", "mamba2"),
            ]:
                ka, kb = (ds, reg, a_arm), (ds, reg, b_arm)
                if ka in p4_seed_map and kb in p4_seed_map:
                    summary["phase4_paired_contrasts"][f"{ds}|{reg}|{label}"] = paired_diff_stats(
                        p4_seed_map[ka], p4_seed_map[kb]
                    )

    (RES / "v2_master_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write concise human-readable Markdown audit report
    md = ["# Paper 9 v2 — Master Statistical Audit\n"]
    md.append("## Cell Counts\n")
    for k, v in summary["counts"].items():
        md.append(f"- `{k}`: **{v}**")

    md.append("\n## Phase 2: Dual Protocol (Common Recipe vs Per-Arm Tuned)\n")
    md.append("| Dataset | SNR | Arm | Protocol A (50 ep) | Protocol B (150 ep tuned) | Δ(B-A) [95% CI] | p |")
    md.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: |")
    for ds in ("ottawa_disjoint", "seu_cross_speed", "xjtu_fwd"):
        for snr in (0.0, -6.0):
            for arm in ("bm3", "bm3_frozen_all", "bm3_frozen_nogate", "bm3_frozen_add", "s4d"):
                ka = f"{ds}|common_recipe|{snr:+.1f}dB|{arm}"
                kb = f"{ds}|per_arm_tuned|{snr:+.1f}dB|{arm}"
                kc = f"{ds}|{snr:+.1f}dB|{arm}|B_minus_A"
                if ka in summary["phase2"] and kb in summary["phase2"]:
                    a = summary["phase2"][ka]
                    b = summary["phase2"][kb]
                    c = summary["phase2_paired_contrasts"][kc]
                    md.append(
                        f"| {ds} | {snr:+.0f} dB | `{arm}` | {a['mean']:.2f}±{a['sd']:.2f} | "
                        f"{b['mean']:.2f}±{b['sd']:.2f} | {c['delta_mean']:+.2f} [{c['ci95_lo']:+.2f}, {c['ci95_hi']:+.2f}] | {c['p_val']:.4f} |"
                    )

    md.append("\n## Phase 3: Cross-Architecture Attribution (Per-Arm Tuned, 150 ep)\n")
    md.append("| Dataset | SNR | Contrast | Δ (pp) | 95% CI | p |")
    md.append("| :--- | :---: | :--- | :---: | :---: | :---: |")
    for k, c in sorted(summary["phase3_paired_contrasts"].items()):
        ds, snr, label = k.split("|")
        md.append(
            f"| {ds} | {snr} | `{label}` | {c['delta_mean']:+.2f} | [{c['ci95_lo']:+.2f}, {c['ci95_hi']:+.2f}] | {c['p_val']:.4f} |"
        )

    md.append("\n## Phase 4: 4-Regime OOD Noise Matrix\n")
    md.append("| Dataset | Regime | Arm | Mean ± SD | 95% CI |")
    md.append("| :--- | :--- | :--- | :---: | :---: |")
    for k, v in sorted(summary["phase4"].items()):
        ds, reg, arm = k.split("|")
        md.append(f"| {ds} | `{reg}` | `{arm}` | {v['mean']:.2f}±{v['sd']:.2f} | [{v['ci95_lo']:.2f}, {v['ci95_hi']:.2f}] |")

    (RES / "v2_master_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[OK] Wrote v2_master_summary.json and v2_master_summary.md")
    print("Counts:", summary["counts"])


if __name__ == "__main__":
    main()
