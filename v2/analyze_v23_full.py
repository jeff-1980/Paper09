"""Comprehensive statistical analysis for Paper 9 v2.3 Stage B controls (B1-B5 + Gating Probe).

Reads:
  - results/v23_controls.jsonl (245 cells)
  - results/v23_gating_probe.json
  - results/phase2_dual_protocol.jsonl, phase3_cross_arch.jsonl, phase4_noise_ood.jsonl, tier2_controls.jsonl

Outputs:
  - results/v23_full_summary.json
  - results/v23_full_summary.md
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def desc(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=float)
    n = len(a)
    m = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t95 = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    return {"n": n, "mean": round(m, 2), "sd": round(sd, 2), "ci_lo": round(m - t95 * se, 2), "ci_hi": round(m + t95 * se, 2)}


def paired(a: dict[int, float], b: dict[int, float]) -> dict:
    seeds = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in seeds], dtype=float)
    n = len(d)
    md = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t95 = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    if n > 1 and sd > 1e-12:
        t_stat = md / se
        p = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    else:
        t_stat, p = 0.0, 1.0
    return {
        "n": n, "delta": round(md, 2), "sd": round(sd, 2),
        "ci_lo": round(md - t95 * se, 2), "ci_hi": round(md + t95 * se, 2),
        "p_raw": round(p, 6), "pos": int((d > 0).sum()), "neg": int((d < 0).sum()),
    }


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    rmax = 0.0
    for r, idx in enumerate(order):
        rmax = max(rmax, min(1.0, float(pvals[idx]) * (m - r)))
        adj[idx] = rmax
    return [round(float(x), 6) for x in adj]


def main() -> None:
    rows = load_jsonl(RES / "v23_controls.jsonl")
    probe = json.loads((RES / "v23_gating_probe.json").read_text(encoding="utf-8"))
    p2 = load_jsonl(RES / "phase2_dual_protocol.jsonl")
    p4 = load_jsonl(RES / "phase4_noise_ood.jsonl")
    t2 = load_jsonl(RES / "tier2_controls.jsonl")

    print(f"Total v23 rows: {len(rows)} | blocks: {dict(Counter(r['block'] for r in rows))}")

    # Reference maps from v2/Tier2
    p2_b = defaultdict(dict)
    for r in p2:
        if r["protocol"] == "per_arm_tuned" and float(r["eval_snr_db"]) == -6.0:
            p2_b[(r["dataset"], r["arm"])][r["seed"]] = float(r["final_test_macro_f1"])
    p2_a = defaultdict(dict)
    for r in p2:
        if r["protocol"] == "common_recipe" and float(r["eval_snr_db"]) == -6.0:
            p2_a[(r["dataset"], r["arm"])][r["seed"]] = float(r["final_test_macro_f1"])
    p4_pink = defaultdict(dict)
    for r in p4:
        if r["train_noise_type"] == "pink_impulsive" and r["eval_noise_type"] == "pink_impulsive":
            p4_pink[(r["dataset"], r["arm"])][r["seed"]] = float(r["final_test_macro_f1"])
    t2d_map = defaultdict(dict)
    for r in t2:
        if r["block"] == "T2D_RESONANT_IMP":
            t2d_map[r["arm"]][r["seed"]] = float(r["final_test_macro_f1"])

    # Index v23 rows
    b1_traj = defaultdict(dict)
    b1_2x2 = defaultdict(dict)
    b2_map = defaultdict(dict)
    b2_cls = defaultdict(list)
    b2_brg = defaultdict(lambda: defaultdict(list))
    b3_map = defaultdict(dict)
    b4_rf = defaultdict(dict)
    b4_sens = defaultdict(dict)
    b5_map = defaultdict(dict)

    for r in rows:
        blk = r["block"]
        s = int(r["seed"])
        if blk == "B1_TRAJ":
            b1_traj[(r["dataset"], r["arm"])][s] = r
        elif blk == "B1_2X2":
            b1_2x2[(r["dataset"], r["arm"], r["epochs"], r["warmup_epochs"])][s] = float(r["final_test_macro_f1"])
        elif blk == "B2_XJTU_MULTISPLIT":
            k = (r["dataset"], r["noise_type"], r["arm"])
            b2_map[k][s] = float(r["final_test_macro_f1"])
            b2_cls[k].append(r["per_class_f1"])
            for bname, bdict in r["per_bearing"].items():
                b2_brg[k][bname].append(float(bdict["acc_pct"]))
        elif blk == "B3_SEL_NOGATE":
            b3_map[(r["dataset"], r["noise_type"])][s] = float(r["final_test_macro_f1"])
        elif blk == "B4_WIDE_TCN":
            b4_rf[r["noise_type"]][s] = float(r["final_test_macro_f1"])
        elif blk == "B4_SENS":
            b4_sens[(r["noise_type"], r["arm"])][s] = float(r["final_test_macro_f1"])
        elif blk == "B5_PU_FACTORS":
            b5_map[(r["dataset"], r["arm"])][s] = float(r["final_test_macro_f1"])

    md = ["# Paper 9 v2.3 — Stage B Complete Statistical Summary (245 runs + Gating Probe)\n"]

    # ── B1 Summary ──
    md.append("## B1. Controlled Training Dynamics (Fixed lr=3e-4, -6 dB AWGN)\n")
    md.append("### B1a. Same-Trajectory Checkpoints (ep 50 / 100 / 150, warmup=5)\n")
    md.append("| Dataset | Arm | ep50 | ep100 | ep150 | Δ(150−50) | p_raw |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    b1a_out = []
    for ds in ("ottawa_disjoint", "xjtu_fwd"):
        for arm in ("bm3", "bm3_frozen_all", "bm3_frozen_nogate", "s4d"):
            d50 = {s: r["checkpoints"]["ep50"]["test_macro_f1"] for s, r in b1_traj[(ds, arm)].items()}
            d100 = {s: r["checkpoints"]["ep100"]["test_macro_f1"] for s, r in b1_traj[(ds, arm)].items()}
            d150 = {s: r["checkpoints"]["ep150"]["test_macro_f1"] for s, r in b1_traj[(ds, arm)].items()}
            st50, st100, st150 = desc(list(d50.values())), desc(list(d100.values())), desc(list(d150.values()))
            pr = paired(d150, d50)
            b1a_out.append({"dataset": ds, "arm": arm, "ep50": st50, "ep100": st100, "ep150": st150, "delta_150_50": pr})
            md.append(f"| {ds} | `{arm}` | {st50['mean']:.2f}±{st50['sd']:.2f} | {st100['mean']:.2f}±{st100['sd']:.2f} | {st150['mean']:.2f}±{st150['sd']:.2f} | {pr['delta']:+.2f} [{pr['ci_lo']:+.2f},{pr['ci_hi']:+.2f}] | {pr['p_raw']:.4f} |")

    md.append("\n### B1b. 2×2 Budget (50 vs 150) × Warmup (0 vs 5) Isolation (Fixed lr=3e-4)\n")
    md.append("| Dataset | Arm | ep50_w0 (Proto A) | ep50_w5 | ep150_w0 | ep150_w5 | Proto B (tuned LR) |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    b1b_out = []
    for ds in ("ottawa_disjoint", "xjtu_fwd"):
        for arm in ("s4d", "bm3_frozen_nogate"):
            c50_0 = desc(list(p2_a[(ds, arm)].values()))
            c50_5 = desc(list(b1_2x2[(ds, arm, 50, 5)].values()))
            c150_0 = desc(list(b1_2x2[(ds, arm, 150, 0)].values()))
            c150_5 = desc([r["final_test_macro_f1"] for r in b1_traj[(ds, arm)].values()])
            cb = desc(list(p2_b[(ds, arm)].values()))
            b1b_out.append({"dataset": ds, "arm": arm, "ep50_w0": c50_0, "ep50_w5": c50_5, "ep150_w0": c150_0, "ep150_w5": c150_5, "proto_b": cb})
            md.append(f"| {ds} | `{arm}` | {c50_0['mean']:.2f}±{c50_0['sd']:.2f} | {c50_5['mean']:.2f}±{c50_5['sd']:.2f} | {c150_0['mean']:.2f}±{c150_0['sd']:.2f} | {c150_5['mean']:.2f}±{c150_5['sd']:.2f} | {cb['mean']:.2f}±{cb['sd']:.2f} |")

    # ── B2 Summary ──
    md.append("\n## B2. XJTU-SY Multi-Physical-Bearing Splits (xjtu_rev & xjtu_fold3, -6 dB)\n")
    md.append("| Split | Noise | Arm | Macro-F1 | OR F1 (c0) | IR F1 (c1) | Per-Bearing Acc (mean %) |")
    md.append("| :--- | :--- | :--- | :---: | :---: | :---: | :--- |")
    b2_out = []
    b2_contrasts = []
    for ds in ("xjtu_rev", "xjtu_fold3"):
        for nt in ("awgn", "resonant_impulsive"):
            for arm in ("bm3", "bm3_frozen_all", "bm3_frozen_nogate", "tcn_glu"):
                k = (ds, nt, arm)
                st = desc(list(b2_map[k].values()))
                c0 = float(np.mean([x["c0"] for x in b2_cls[k]]))
                c1 = float(np.mean([x["c1"] for x in b2_cls[k]]))
                brg_s = ", ".join(f"{b}:{np.mean(vs):.1f}" for b, vs in sorted(b2_brg[k].items()))
                b2_out.append({"dataset": ds, "noise": nt, "arm": arm, "f1": st, "or_f1": round(c0, 2), "ir_f1": round(c1, 2), "per_bearing": {b: round(float(np.mean(vs)), 2) for b, vs in sorted(b2_brg[k].items())}})
                md.append(f"| {ds} | {nt} | `{arm}` | {st['mean']:.2f}±{st['sd']:.2f} | {c0:.2f} | {c1:.2f} | {brg_s} |")
            for lbl, a1, a2 in [
                ("CSG-SSM3 - BM3", "bm3_frozen_all", "bm3"),
                ("NoGate - CSG-SSM3", "bm3_frozen_nogate", "bm3_frozen_all"),
                ("CSG-SSM3 - TCN-GLU", "bm3_frozen_all", "tcn_glu"),
            ]:
                pr = paired(b2_map[(ds, nt, a1)], b2_map[(ds, nt, a2)])
                b2_contrasts.append({"dataset": ds, "noise": nt, "contrast": lbl, **pr})
    b2_h = holm([c["p_raw"] for c in b2_contrasts])
    for c, ph in zip(b2_contrasts, b2_h):
        c["p_holm"] = ph
    md.append("\n### B2 Paired Contrasts (Holm-Bonferroni across 12 B2 contrasts)\n")
    md.append("| Split | Noise | Contrast | Δ (pp) | 95% CI | p_raw | p_holm |")
    md.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
    for c in b2_contrasts:
        md.append(f"| {c['dataset']} | {c['noise']} | {c['contrast']} | {c['delta']:+.2f} | [{c['ci_lo']:+.2f},{c['ci_hi']:+.2f}] | {c['p_raw']:.4f} | {c['p_holm']:.4f} |")

    # ── B3 Summary (Complete 2x2 Selectivity x Gating) ──
    md.append("\n## B3. Complete 2×2 Selectivity × Gating Table (-6 dB)\n")
    md.append("| Dataset | Noise | Sel+Gate (BM3) | Frozen+Gate (CSG-SSM3) | Sel+NoGate (NEW) | Frozen+NoGate | Δ(SelNoGate−BM3) | Δ(SelNoGate−FrozenNoGate) |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    b3_out = []
    for ds, nt, base_map in [
        ("ottawa_disjoint", "awgn", {a: p2_b[("ottawa_disjoint", a)] for a in ("bm3", "bm3_frozen_all", "bm3_frozen_nogate")}),
        ("ottawa_disjoint", "pink_impulsive", {a: p4_pink[("ottawa_disjoint", a)] for a in ("bm3", "bm3_frozen_all", "bm3_frozen_nogate")}),
        ("xjtu_fwd", "awgn", {a: p2_b[("xjtu_fwd", a)] for a in ("bm3", "bm3_frozen_all", "bm3_frozen_nogate")}),
        ("xjtu_fwd", "resonant_impulsive", {a: t2d_map[a] for a in ("bm3", "bm3_frozen_all", "bm3_frozen_nogate")}),
    ]:
        sng = b3_map[(ds, nt)]
        s_bm3, s_csg, s_sng, s_fng = desc(list(base_map["bm3"].values())), desc(list(base_map["bm3_frozen_all"].values())), desc(list(sng.values())), desc(list(base_map["bm3_frozen_nogate"].values()))
        p_vs_bm3 = paired(sng, base_map["bm3"])
        p_vs_fng = paired(sng, base_map["bm3_frozen_nogate"])
        b3_out.append({"dataset": ds, "noise": nt, "bm3": s_bm3, "csg_ssm3": s_csg, "sel_nogate": s_sng, "frozen_nogate": s_fng, "sng_vs_bm3": p_vs_bm3, "sng_vs_fng": p_vs_fng})
        md.append(f"| {ds} | {nt} | {s_bm3['mean']:.2f}±{s_bm3['sd']:.2f} | {s_csg['mean']:.2f}±{s_csg['sd']:.2f} | {s_sng['mean']:.2f}±{s_sng['sd']:.2f} | {s_fng['mean']:.2f}±{s_fng['sd']:.2f} | {p_vs_bm3['delta']:+.2f} (p={p_vs_bm3['p_raw']:.4f}) | {p_vs_fng['delta']:+.2f} (p={p_vs_fng['p_raw']:.4f}) |")

    md.append("\n### B3b. Direct Forward Gating Activation Probe (CSG-SSM3, Mean Across 4 Layers)\n")
    md.append("| Dataset | Input Cond | std(y_ssm) | std(silu(z)) | std(y*g) | crest(y_ssm) | crest(y*g) |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for ds, pdict in probe.items():
        for cond, lstats in pdict["activations"].items():
            sy = float(np.mean([l["y_ssm"]["std"] for l in lstats]))
            sg = float(np.mean([l["silu_z"]["std"] for l in lstats]))
            sp_ = float(np.mean([l["gated_prod"]["std"] for l in lstats]))
            cy = float(np.mean([l["y_ssm"]["crest"] for l in lstats]))
            cp = float(np.mean([l["gated_prod"]["crest"] for l in lstats]))
            md.append(f"| {ds} | `{cond}` | {sy:.4f} | {sg:.4f} | {sp_:.4f} | {cy:.2f} | {cp:.2f} |")

    # ── B4 Summary (Wide-RF TCN + Resonant Sensitivity) ──
    md.append("\n## B4. Wide-RF TCN-GLU (RF=53.2 ms) & Resonant-Impulse Parameter Sensitivity (xjtu_fwd -6 dB)\n")
    md.append("### B4a. Wide-RF TCN-GLU vs Standard TCN-GLU (5 ms) & CSG-SSM3\n")
    md.append("| Noise | `tcn_glu` (5 ms) | `tcn_glu_wide` (53.2 ms) | `CSG-SSM3` | Δ(CSG − TCN_wide) | p_raw |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    b4a_out = []
    # Load standard tcn_glu from phase3 for awgn, phase4 for pink_impulsive, tier2 for resonant_impulsive
    p3 = load_jsonl(RES / "phase3_cross_arch.jsonl")
    p3_tcn = {r["seed"]: float(r["final_test_macro_f1"]) for r in p3 if r["dataset"] == "xjtu_fwd" and float(r["eval_snr_db"]) == -6.0 and r["arm"] == "tcn_glu"}
    for nt, std_tcn, csg_m in [
        ("awgn", p3_tcn, p2_b[("xjtu_fwd", "bm3_frozen_all")]),
        ("pink_impulsive", p4_pink[("xjtu_fwd", "tcn_glu")], p4_pink[("xjtu_fwd", "bm3_frozen_all")]),
        ("resonant_impulsive", t2d_map["tcn_glu"], t2d_map["bm3_frozen_all"]),
    ]:
        sw = desc(list(b4_rf[nt].values()))
        ss = desc(list(std_tcn.values()))
        sc = desc(list(csg_m.values()))
        pr = paired(csg_m, b4_rf[nt])
        b4a_out.append({"noise": nt, "tcn_std": ss, "tcn_wide": sw, "csg_ssm3": sc, "csg_vs_wide": pr})
        md.append(f"| {nt} | {ss['mean']:.2f}±{ss['sd']:.2f} | {sw['mean']:.2f}±{sw['sd']:.2f} | {sc['mean']:.2f}±{sc['sd']:.2f} | {pr['delta']:+.2f} [{pr['ci_lo']:+.2f},{pr['ci_hi']:+.2f}] | {pr['p_raw']:.4f} |")

    md.append("\n### B4b. Resonant-Impulse Parameter Sensitivity Sweep (xjtu_fwd -6 dB)\n")
    md.append("| Regime | `CSG-SSM3` | `BM3-NoGate` | `tcn_glu_wide` | Δ(NoGate−CSG) | Δ(CSG−TCN_wide) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    b4b_out = []
    for rname in ("res_fast_2k_0.5ms", "res_heavy_6k_3.0ms"):
        sc = desc(list(b4_sens[(rname, "bm3_frozen_all")].values()))
        sn = desc(list(b4_sens[(rname, "bm3_frozen_nogate")].values()))
        sw = desc(list(b4_sens[(rname, "tcn_glu_wide")].values()))
        p_ng = paired(b4_sens[(rname, "bm3_frozen_nogate")], b4_sens[(rname, "bm3_frozen_all")])
        p_tw = paired(b4_sens[(rname, "bm3_frozen_all")], b4_sens[(rname, "tcn_glu_wide")])
        b4b_out.append({"regime": rname, "csg": sc, "nogate": sn, "tcn_wide": sw, "ng_vs_csg": p_ng, "csg_vs_tw": p_tw})
        md.append(f"| `{rname}` | {sc['mean']:.2f}±{sc['sd']:.2f} | {sn['mean']:.2f}±{sn['sd']:.2f} | {sw['mean']:.2f}±{sw['sd']:.2f} | {p_ng['delta']:+.2f} (p={p_ng['p_raw']:.4f}) | {p_tw['delta']:+.2f} (p={p_tw['p_raw']:.4f}) |")

    # ── B5 Summary (PU Compound-Shift Disentanglement) ──
    md.append("\n## B5. Paderborn (PU) Compound-Shift Factor Disentanglement (0 dB AWGN)\n")
    md.append("| Split | Shift Type | `CSG-SSM3` | `Hilbert SES-MLP` |")
    md.append("| :--- | :--- | :---: | :---: |")
    b5_out = []
    for ds, desc_lbl in [
        ("pu_same_speed_art2real", "Same 1500 rpm, artificial → real bearings"),
        ("pu_same_bearing_speed", "Same real bearings, 1500 → 900 rpm (-40% speed)"),
    ]:
        sc = desc(list(b5_map[(ds, "bm3_frozen_all")].values()))
        sm = desc(list(b5_map[(ds, "hilbert_ses_mlp")].values()))
        b5_out.append({"dataset": ds, "shift": desc_lbl, "csg_ssm3": sc, "ses_mlp": sm})
        md.append(f"| `{ds}` | {desc_lbl} | {sc['mean']:.2f}±{sc['sd']:.2f} | {sm['mean']:.2f}±{sm['sd']:.2f} |")

    out_json = {
        "total_v23_runs": len(rows),
        "grand_total_runs": 938 + len(rows),
        "B1a_trajectory": b1a_out,
        "B1b_2x2": b1b_out,
        "B2_multisplit": b2_out,
        "B2_contrasts": b2_contrasts,
        "B3_2x2": b3_out,
        "B3_probe": probe,
        "B4a_wide_tcn": b4a_out,
        "B4b_sensitivity": b4b_out,
        "B5_pu_factors": b5_out,
    }
    (RES / "v23_full_summary.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    (RES / "v23_full_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[OK] Wrote results/v23_full_summary.json and results/v23_full_summary.md")


if __name__ == "__main__":
    main()
