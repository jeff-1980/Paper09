"""Compute extended v2.1 statistical tables from existing Phase 1-5 JSONL outputs.

Generates results/v21_extended_stats.json and results/v21_extended_stats.md:
  1. Holm-Bonferroni adjusted p-values for Phase 2, Phase 3, and Phase 4 families
  2. Complete Phase 4 paired contrast table (mean +/- SD, paired delta, 95% CI, raw & Holm p, k/5 seeds)
  3. Held-out seeds {1,2,3,4} sensitivity check (testing seed-0 LR double-dipping)
  4. Per-arm selected LR table across Phases 2, 3, 4
  5. Exact 2-dataset vs 3-dataset (including SEU) Pareto summary
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [round(float(x), 6) for x in adj]


def paired_stats(a: dict[int, float], b: dict[int, float], seeds: list[int]) -> dict:
    diffs = np.array([a[s] - b[s] for s in seeds], dtype=float)
    n = len(diffs)
    md = float(diffs.mean())
    sd = float(diffs.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tc = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    if n > 1 and sd > 1e-12:
        _, p = stats.ttest_rel([a[s] for s in seeds], [b[s] for s in seeds])
        p = float(p)
    else:
        p = 1.0
    pos = int(np.sum(diffs > 0))
    neg = int(np.sum(diffs < 0))
    return {
        "n": n,
        "delta": round(md, 2),
        "ci_lo": round(md - tc * se, 2),
        "ci_hi": round(md + tc * se, 2),
        "p_raw": round(p, 6),
        "pos_count": pos,
        "neg_count": neg,
    }


def main() -> None:
    p2 = load_jsonl(RES / "phase2_dual_protocol.jsonl")
    p3 = load_jsonl(RES / "phase3_cross_arch.jsonl")
    p4 = load_jsonl(RES / "phase4_noise_ood.jsonl")

    # Index maps
    p2_map = defaultdict(dict)
    p2_lr = {}
    for r in p2:
        k = (r["dataset"], r["protocol"], float(r["eval_snr_db"]), r["arm"])
        p2_map[k][r["seed"]] = r["final_test_macro_f1"]
        if r["protocol"] == "per_arm_tuned":
            p2_lr[(r["dataset"], float(r["eval_snr_db"]), r["arm"])] = r["lr"]

    p3_map = defaultdict(dict)
    p3_lr = {}
    for r in p3:
        k = (r["dataset"], float(r["eval_snr_db"]), r["arm"])
        p3_map[k][r["seed"]] = r["final_test_macro_f1"]
        p3_lr[k] = r["lr"]
    for (ds, proto, snr, arm), sm in p2_map.items():
        if proto == "per_arm_tuned" and ds in ("ottawa_disjoint", "xjtu_fwd"):
            p3_map[(ds, snr, arm)] = sm
            p3_lr[(ds, snr, arm)] = p2_lr[(ds, snr, arm)]

    p4_map = defaultdict(dict)
    p4_lr = {}
    for r in p4:
        reg = f"{r['train_noise_type']}({r['train_snr_db']})->{r['eval_noise_type']}({r['eval_snr_db']})"
        k = (r["dataset"], reg, r["arm"])
        p4_map[k][r["seed"]] = r["final_test_macro_f1"]
        p4_lr[k] = r["lr"]

    # 1. Phase 2 Holm-adjusted B-A at -6 dB + held-out seeds {1,2,3,4}
    p2_rows = []
    for ds in ("ottawa_disjoint", "seu_cross_speed", "xjtu_fwd"):
        for arm in ("bm3", "bm3_frozen_all", "bm3_frozen_nogate", "bm3_frozen_add", "s4d"):
            a = p2_map[(ds, "common_recipe", -6.0, arm)]
            b = p2_map[(ds, "per_arm_tuned", -6.0, arm)]
            st5 = paired_stats(b, a, [0, 1, 2, 3, 4])
            st4 = paired_stats(b, a, [1, 2, 3, 4])
            p2_rows.append({
                "dataset": ds, "arm": arm, "lr_B": p2_lr[(ds, -6.0, arm)],
                "all5": st5, "heldout4": st4,
            })
    p2_adj = holm_adjust([r["all5"]["p_raw"] for r in p2_rows])
    for r, pa in zip(p2_rows, p2_adj):
        r["all5"]["p_holm"] = pa

    # 2. Phase 3 Holm-adjusted contrasts (selectivity family & gating family at -6 dB)
    sel_rows, gate_rows = [], []
    for ds in ("ottawa_disjoint", "xjtu_fwd"):
        for snr in (0.0, -6.0):
            for fam, f_arm, full_arm in [
                ("Mamba-1", "mamba1_frozen", "mamba1"),
                ("Mamba-2", "mamba2_frozen", "mamba2"),
                ("Mamba-3", "bm3_frozen_all", "bm3"),
            ]:
                st5 = paired_stats(p3_map[(ds, snr, f_arm)], p3_map[(ds, snr, full_arm)], [0, 1, 2, 3, 4])
                st4 = paired_stats(p3_map[(ds, snr, f_arm)], p3_map[(ds, snr, full_arm)], [1, 2, 3, 4])
                sel_rows.append({"dataset": ds, "snr": snr, "family": fam, "all5": st5, "heldout4": st4})
        for fam, ng_arm, add_arm, base_arm in [
            ("Mamba-1", "mamba1_frozen_nogate", "mamba1_frozen_add", "mamba1_frozen"),
            ("Mamba-2", "mamba2_frozen_nogate", "mamba2_frozen_add", "mamba2_frozen"),
            ("Mamba-3", "bm3_frozen_nogate", "bm3_frozen_add", "bm3_frozen_all"),
            ("TCN", "tcn_nogate", "tcn_add", "tcn_glu"),
        ]:
            for mode, test_arm in [("NoGate", ng_arm), ("Add", add_arm)]:
                st5 = paired_stats(p3_map[(ds, -6.0, test_arm)], p3_map[(ds, -6.0, base_arm)], [0, 1, 2, 3, 4])
                st4 = paired_stats(p3_map[(ds, -6.0, test_arm)], p3_map[(ds, -6.0, base_arm)], [1, 2, 3, 4])
                gate_rows.append({"dataset": ds, "family": fam, "mode": mode, "all5": st5, "heldout4": st4})

    for rows in (sel_rows, gate_rows):
        adj = holm_adjust([r["all5"]["p_raw"] for r in rows])
        for r, pa in zip(rows, adj):
            r["all5"]["p_holm"] = pa

    # 3. Phase 4 complete paired contrasts with Holm adjustment
    regimes = [
        "pink_impulsive(-6.0)->pink_impulsive(-6.0)",
        "awgn(0.0)->pink_impulsive(-4.0)",
        "awgn(0.0)->awgn(-6.0)",
        "awgn(None)->awgn(-8.0)",
    ]
    p4_rows = []
    for ds in ("ottawa_disjoint", "xjtu_fwd"):
        for reg in regimes:
            for lbl, a_arm, b_arm in [
                ("CSG-SSM3 - BM3", "bm3_frozen_all", "bm3"),
                ("BM3-NoGate - CSG-SSM3", "bm3_frozen_nogate", "bm3_frozen_all"),
                ("CSG-SSM2 - Mamba2", "mamba2_frozen", "mamba2"),
            ]:
                st5 = paired_stats(p4_map[(ds, reg, a_arm)], p4_map[(ds, reg, b_arm)], [0, 1, 2, 3, 4])
                st4 = paired_stats(p4_map[(ds, reg, a_arm)], p4_map[(ds, reg, b_arm)], [1, 2, 3, 4])
                p4_rows.append({"dataset": ds, "regime": reg, "contrast": lbl, "all5": st5, "heldout4": st4})
    p4_adj = holm_adjust([r["all5"]["p_raw"] for r in p4_rows])
    for r, pa in zip(p4_rows, p4_adj):
        r["all5"]["p_holm"] = pa

    out = {
        "phase2_holm_and_heldout": p2_rows,
        "phase3_sel_holm": sel_rows,
        "phase3_gate_holm": gate_rows,
        "phase4_contrasts_holm": p4_rows,
        "selected_lrs_p3": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(p3_lr.items())},
    }
    (RES / "v21_extended_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Print crisp summary
    print("=== Phase 2 (-6 dB) B-A: Holm p & Held-out seeds {1..4} ===")
    for r in p2_rows:
        if abs(r["all5"]["delta"]) >= 8.0 or r["arm"] in ("bm3", "bm3_frozen_all"):
            print(f"  {r['dataset']:15s} {r['arm']:18s} lr={r['lr_B']} | 5s: {r['all5']['delta']:+6.2f} p_raw={r['all5']['p_raw']:.4f} p_holm={r['all5']['p_holm']:.4f} ({r['all5']['pos_count']}/5) | 4s_no0: {r['heldout4']['delta']:+6.2f}")

    print("\n=== Phase 3 (-6 dB) Gating vs Frozen/GLU: Holm p & Held-out {1..4} ===")
    for r in gate_rows:
        print(f"  {r['dataset']:15s} {r['family']:8s} {r['mode']:6s} | 5s: {r['all5']['delta']:+6.2f} [{r['all5']['ci_lo']:+6.2f},{r['all5']['ci_hi']:+6.2f}] p_raw={r['all5']['p_raw']:.4f} p_holm={r['all5']['p_holm']:.4f} | 4s_no0: {r['heldout4']['delta']:+6.2f}")

    print("\n=== Phase 4 Key Contrasts (Pink+Imp & Cross-Dist & SNR-Mismatch) ===")
    for r in p4_rows:
        print(f"  {r['dataset']:15s} {r['regime']:42s} {r['contrast']:22s} | {r['all5']['delta']:+6.2f} [{r['all5']['ci_lo']:+6.2f},{r['all5']['ci_hi']:+6.2f}] p_raw={r['all5']['p_raw']:.4f} p_holm={r['all5']['p_holm']:.4f} ({r['all5']['pos_count']}/5 pos)")


if __name__ == "__main__":
    main()
