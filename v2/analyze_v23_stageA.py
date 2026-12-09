"""Stage A forensic statistical audit for Paper 9 v2.3 (MSSP Major Revision).

Computes from existing Phase 2-4 & Tier 2 JSONL/JSON outputs (zero GPU):
  1. Complete Phase 4 24-contrast family with paired delta, 95% CI, raw p, Holm-Bonferroni p.
  2. Complete Tier 2 contrast family (T2-A, T2-B, T2-D) with both within-block and global Holm p.
  3. TOST equivalence analysis (90% CI + p_TOST at delta = 5, 10, 15 pp) for T2-D CSG-SSM3 vs BM3.
  4. Verified Paderborn (PU) artificial vs real damage composition audit.
  5. Unified 938-run inventory (preregistered Phases 1-5 vs revision-driven Tier 2).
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
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [round(float(x), 6) for x in adj]


def paired_stats_vals(diffs: np.ndarray) -> dict:
    n = len(diffs)
    md = float(diffs.mean())
    sd = float(diffs.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t95 = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    t90 = float(stats.t.ppf(0.95, df=n - 1)) if n > 1 else 0.0
    if n > 1 and sd > 1e-12:
        t_stat = md / se
        p_raw = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    else:
        t_stat, p_raw = 0.0, 1.0
    return {
        "n": n,
        "delta": round(md, 2),
        "sd": round(sd, 2),
        "ci95_lo": round(md - t95 * se, 2),
        "ci95_hi": round(md + t95 * se, 2),
        "ci90_lo": round(md - t90 * se, 2),
        "ci90_hi": round(md + t90 * se, 2),
        "t_stat": round(t_stat, 4),
        "p_raw": round(p_raw, 6),
        "pos_count": int(np.sum(diffs > 0)),
        "neg_count": int(np.sum(diffs < 0)),
    }


def tost_paired(diffs: np.ndarray, margins: tuple[float, ...] = (5.0, 10.0, 15.0)) -> dict:
    n = len(diffs)
    md = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    se = sd / math.sqrt(n)
    out = {}
    for d in margins:
        # H01: mu <= -d vs Ha1: mu > -d  (upper tail)
        t_low = (md - (-d)) / se
        p_low = float(stats.t.sf(t_low, df=n - 1))
        # H02: mu >= +d vs Ha2: mu < +d  (lower tail)
        t_high = (md - d) / se
        p_high = float(stats.t.cdf(t_high, df=n - 1))
        p_tost = max(p_low, p_high)
        out[f"margin_{int(d)}pp"] = {
            "margin_pp": d,
            "p_low": round(p_low, 6),
            "p_high": round(p_high, 6),
            "p_tost": round(p_tost, 6),
            "equivalent_at_0.05": bool(p_tost < 0.05),
        }
    return out


def main() -> None:
    p4 = load_jsonl(RES / "phase4_noise_ood.jsonl")
    t2 = json.loads((RES / "tier2_summary.json").read_text(encoding="utf-8"))

    # 1. Phase 4 full 24-contrast family
    p4_map = defaultdict(dict)
    for r in p4:
        reg = f"{r['train_noise_type']}({r['train_snr_db']})->{r['eval_noise_type']}({r['eval_snr_db']})"
        p4_map[(r["dataset"], reg, r["arm"])][r["seed"]] = float(r["final_test_macro_f1"])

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
                a = p4_map[(ds, reg, a_arm)]
                b = p4_map[(ds, reg, b_arm)]
                diffs = np.array([a[s] - b[s] for s in range(5)], dtype=float)
                st = paired_stats_vals(diffs)
                p4_rows.append({"dataset": ds, "regime": reg, "contrast": lbl, **st})

    p4_holm = holm_adjust([r["p_raw"] for r in p4_rows])
    for r, ph in zip(p4_rows, p4_holm):
        r["p_holm_24"] = ph

    # 2. Tier 2 full family Holm adjustment (within-block + global)
    t2_rows = []
    for name, c in t2["contrasts"].items():
        block = name.split("_")[0]
        diffs = np.asarray(c["values"], dtype=float)
        st = paired_stats_vals(diffs)
        t2_rows.append({"name": name, "block": block, **st})

    global_holm = holm_adjust([r["p_raw"] for r in t2_rows])
    for r, ph in zip(t2_rows, global_holm):
        r["p_holm_global"] = ph

    by_block = defaultdict(list)
    for i, r in enumerate(t2_rows):
        by_block[r["block"]].append(i)
    for blk, idxs in by_block.items():
        bh = holm_adjust([t2_rows[i]["p_raw"] for i in idxs])
        for i, ph in zip(idxs, bh):
            t2_rows[i]["p_holm_block"] = ph

    # 3. TOST equivalence for T2-D CSG-SSM3 vs BM3
    t2d_diffs = np.asarray(t2["contrasts"]["T2D_xjtu_res-6_csgssm3_vs_bm3"]["values"], dtype=float)
    t2d_tost = {
        "contrast": "T2D_xjtu_res-6_csgssm3_vs_bm3",
        "stats": paired_stats_vals(t2d_diffs),
        "tost": tost_paired(t2d_diffs, (5.0, 10.0, 15.0)),
    }

    # 4. Verified PU artificial vs real damage composition (per Lessmeier et al. 2016)
    pu_artificial = {"KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KI01", "KI03", "KI05", "KI07", "KI08"}
    pu_train = ["KA01", "KA03", "KA05", "KA06", "KA04", "KA16", "KI01", "KI03", "KI05", "KI07", "KI04", "KI14"]
    pu_test = ["KA07", "KA08", "KA15", "KA22", "KI08", "KI17", "KI18", "KI21"]
    pu_audit = {
        "train_total": len(pu_train),
        "train_artificial": sum(b in pu_artificial for b in pu_train),
        "train_real": sum(b not in pu_artificial for b in pu_train),
        "test_total": len(pu_test),
        "test_artificial": sum(b in pu_artificial for b in pu_test),
        "test_real": sum(b not in pu_artificial for b in pu_test),
        "train_cond": "N15_M07_F10 (1500 rpm)",
        "test_cond": "N09_M07_F10 (900 rpm)",
    }

    out = {
        "phase4_24_family": p4_rows,
        "tier2_family": t2_rows,
        "t2d_equivalence_tost": t2d_tost,
        "pu_composition_audit": pu_audit,
        "historical_v22_inventory_938": {
            "status": "HISTORICAL PRE-v2.6 SNAPSHOT (includes 10 retracted no-op T2-A runs; active v2.7/v2.8 total is 1,253 valid runs + 2 probes)",
            "preregistered_phase1_g1_smoke": 14,
            "preregistered_phase2_dual_protocol": 300,
            "preregistered_phase3_cross_arch": 220,
            "preregistered_phase4_noise_ood": 280,
            "preregistered_phase5_efficiency": 8,
            "preregistered_subtotal": 822,
            "revision_tier2_controls_historical_incl_10_t2a_noop": 115,
            "revision_tier2_controls_valid_excl_t2a": 105,
            "revision_tier2_efficiency": 1,
            "revision_subtotal_historical": 116,
            "grand_total_historical_v22": 938,
        },
    }
    (RES / "v23_stageA_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Compact Markdown summary
    lines = ["# Stage A Forensic Statistical Audit (v2.3)\n"]
    lines.append("## 1. Phase 4 Complete 24-Contrast Holm-Bonferroni Family\n")
    lines.append("| Dataset | Regime | Contrast | Δ (pp) | 95% CI | p_raw | p_holm (24) | k/5 |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in p4_rows:
        lines.append(
            f"| {r['dataset']} | `{r['regime']}` | {r['contrast']} | {r['delta']:+.2f} | "
            f"[{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}] | {r['p_raw']:.4f} | {r['p_holm_24']:.4f} | {r['pos_count']}/5 |"
        )
    lines.append("\n## 2. Tier 2 Complete Holm-Bonferroni Family\n")
    lines.append("| Block | Contrast | Δ (pp) | 95% CI | p_raw | p_holm_block | p_holm_global |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in t2_rows:
        lines.append(
            f"| {r['block']} | `{r['name']}` | {r['delta']:+.2f} | "
            f"[{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}] | {r['p_raw']:.5f} | {r['p_holm_block']:.5f} | {r['p_holm_global']:.5f} |"
        )
    lines.append("\n## 3. TOST Equivalence Check (T2-D: CSG-SSM3 vs BM3)\n")
    st = t2d_tost["stats"]
    lines.append(f"- Paired Δ = **{st['delta']:+.2f} pp**, 95% CI `[{st['ci95_lo']:+.2f}, {st['ci95_hi']:+.2f}]`, 90% CI `[{st['ci90_lo']:+.2f}, {st['ci90_hi']:+.2f}]`, p_raw = `{st['p_raw']:.4f}`")
    for k, v in t2d_tost["tost"].items():
        lines.append(f"- Margin ±{v['margin_pp']:.0f} pp: p_TOST = `{v['p_tost']:.4f}` → equivalent={v['equivalent_at_0.05']}")
    lines.append("\n## 4. PU Artificial vs Real Composition Audit\n")
    lines.append(f"- Train ({pu_audit['train_cond']}): **{pu_audit['train_artificial']}/{pu_audit['train_total']} artificial**, {pu_audit['train_real']}/{pu_audit['train_total']} real")
    lines.append(f"- Test ({pu_audit['test_cond']}): **{pu_audit['test_artificial']}/{pu_audit['test_total']} artificial**, {pu_audit['test_real']}/{pu_audit['test_total']} real")
    (RES / "v23_stageA_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[OK] Wrote results/v23_stageA_stats.json and results/v23_stageA_stats.md")


if __name__ == "__main__":
    main()
