import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats

RES = Path(__file__).resolve().parents[1] / "results"

def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

def mean_sd_ci(vals):
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tcrit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": m,
        "sd": sd,
        "ci_low": m - tcrit * se,
        "ci_high": m + tcrit * se,
        "values": [round(float(x), 4) for x in arr],
    }

def paired_contrast(a_by_seed, b_by_seed):
    seeds = sorted(set(a_by_seed.keys()) & set(b_by_seed.keys()))
    diffs = np.asarray([a_by_seed[s] - b_by_seed[s] for s in seeds], dtype=float)
    st = mean_sd_ci(diffs)
    if len(diffs) > 1 and np.std(diffs, ddof=1) > 0:
        t_stat, p_val = stats.ttest_rel([a_by_seed[s] for s in seeds], [b_by_seed[s] for s in seeds])
        st["t"] = float(t_stat)
        st["p"] = float(p_val)
    else:
        st["t"] = 0.0
        st["p"] = 1.0
    return st

def main():
    t2 = load_jsonl(RES / "tier2_controls.jsonl")
    p2 = load_jsonl(RES / "phase2_dual_protocol.jsonl")
    p3 = load_jsonl(RES / "phase3_cross_arch.jsonl")
    p4 = load_jsonl(RES / "phase4_noise_ood.jsonl")
    eff_t2 = json.loads((RES / "tier2_gated_s4d_efficiency.json").read_text(encoding="utf-8"))
    eff_p5 = json.loads((RES / "phase5_efficiency.json").read_text(encoding="utf-8"))

    # Group Tier 2 by (block, dataset, arm, noise_type, snr_db)
    t2_grp = defaultdict(dict)
    t2_meta = {}
    for r in t2:
        k = (r["block"], r["dataset"], r["arm"], r["noise_type"], float(r["snr_db"]))
        t2_grp[k][int(r["seed"])] = float(r["final_test_macro_f1"])
        t2_meta[k] = {"n_params": r.get("n_params"), "lr": r.get("lr"), "epochs": r.get("epochs")}

    # Index reference arms from Phase 2 (Protocol B per_arm_tuned, 150 ep) & Phase 3 & Phase 4 (matched pink_impulsive -6)
    ref = defaultdict(dict)
    for r in p2:
        if r.get("protocol") == "per_arm_tuned":
            k = (r["dataset"], r["arm"], r["eval_noise_type"], float(r["eval_snr_db"]))
            ref[k][int(r["seed"])] = float(r["final_test_macro_f1"])
    for r in p3:
        k = (r["dataset"], r["arm"], r["eval_noise_type"], float(r["eval_snr_db"]))
        ref[k][int(r["seed"])] = float(r["final_test_macro_f1"])
    for r in p4:
        if r.get("train_noise_type") == "pink_impulsive" and r.get("eval_noise_type") == "pink_impulsive" and float(r.get("eval_snr_db", 0)) == -6.0:
            k = (r["dataset"], r["arm"], "pink_impulsive", -6.0)
            ref[k][int(r["seed"])] = float(r["final_test_macro_f1"])

    summary = {"total_cells": len(t2), "groups": [], "contrasts": {}, "gated_s4d_efficiency": eff_t2, "phase5_efficiency": eff_p5}
    print(f"=== TIER 2 TOTAL CELLS: {len(t2)} ===\n")
    for k in sorted(t2_grp.keys()):
        st = mean_sd_ci([t2_grp[k][s] for s in sorted(t2_grp[k])])
        entry = {"block": k[0], "dataset": k[1], "arm": k[2], "noise_type": k[3], "snr_db": k[4], **t2_meta[k], **st}
        summary["groups"].append(entry)
        print(f"{k[0]:22s} | {k[1]:15s} | {k[2]:26s} | {k[3]:18s} {k[4]:5.1f}dB | n={st['n']} | {st['mean']:6.2f} ± {st['sd']:5.2f} [{st['ci_low']:6.2f}, {st['ci_high']:6.2f}] | lr={t2_meta[k]['lr']}")

    print("\n=== KEY PAIRED CONTRASTS ===")
    def run_c(name, a_dict, b_dict):
        c = paired_contrast(a_dict, b_dict)
        summary["contrasts"][name] = c
        print(f"{name:55s}: Δ = {c['mean']:+6.2f} ± {c['sd']:5.2f} [{c['ci_low']:+6.2f}, {c['ci_high']:+6.2f}], t={c['t']:+6.2f}, p={c['p']:.4g}")

    # T2-A: bm3_frozen_nogate_rmsnorm vs bm3_frozen_nogate & vs bm3_frozen_all on Ottawa
    run_c("T2A_ottawa_awgn-6_rmsnorm_vs_nogate",
          t2_grp[("T2A_RMSNORM", "ottawa_disjoint", "bm3_frozen_nogate_rmsnorm", "awgn", -6.0)],
          ref[("ottawa_disjoint", "bm3_frozen_nogate", "awgn", -6.0)])
    run_c("T2A_ottawa_awgn-6_rmsnorm_vs_csgssm3",
          t2_grp[("T2A_RMSNORM", "ottawa_disjoint", "bm3_frozen_nogate_rmsnorm", "awgn", -6.0)],
          ref[("ottawa_disjoint", "bm3_frozen_all", "awgn", -6.0)])
    run_c("T2A_ottawa_pink-6_rmsnorm_vs_nogate",
          t2_grp[("T2A_RMSNORM", "ottawa_disjoint", "bm3_frozen_nogate_rmsnorm", "pink_impulsive", -6.0)],
          ref[("ottawa_disjoint", "bm3_frozen_nogate", "pink_impulsive", -6.0)])
    run_c("T2A_ottawa_pink-6_rmsnorm_vs_csgssm3",
          t2_grp[("T2A_RMSNORM", "ottawa_disjoint", "bm3_frozen_nogate_rmsnorm", "pink_impulsive", -6.0)],
          ref[("ottawa_disjoint", "bm3_frozen_all", "pink_impulsive", -6.0)])

    # T2-B: Gated-S4D vs S4D & vs CSG-SSM3
    for ds in ["ottawa_disjoint", "xjtu_fwd"]:
        for nt in ["awgn", "pink_impulsive"]:
            run_c(f"T2B_{ds}_{nt}-6_gateds4d_vs_s4d",
                  t2_grp[("T2B_GATED_S4D_NOGATE", ds, "gated_s4d", nt, -6.0)],
                  ref[(ds, "s4d", nt, -6.0)])
            run_c(f"T2B_{ds}_{nt}-6_gateds4d_vs_csgssm3",
                  t2_grp[("T2B_GATED_S4D_NOGATE", ds, "gated_s4d", nt, -6.0)],
                  ref[(ds, "bm3_frozen_all", nt, -6.0)])
        run_c(f"T2B_{ds}_pink-6_m2nogate_vs_m2frozen",
              t2_grp[("T2B_GATED_S4D_NOGATE", ds, "mamba2_frozen_nogate", "pink_impulsive", -6.0)],
              ref[(ds, "mamba2_frozen", "pink_impulsive", -6.0)])
        run_c(f"T2B_{ds}_pink-6_tcnnogate_vs_tcnglu",
              t2_grp[("T2B_GATED_S4D_NOGATE", ds, "tcn_nogate", "pink_impulsive", -6.0)],
              ref[(ds, "tcn_glu", "pink_impulsive", -6.0)])

    # T2-D: Resonant impulsive -6 dB on XJTU
    run_c("T2D_xjtu_res-6_csgssm3_vs_bm3",
          t2_grp[("T2D_RESONANT_IMP", "xjtu_fwd", "bm3_frozen_all", "resonant_impulsive", -6.0)],
          t2_grp[("T2D_RESONANT_IMP", "xjtu_fwd", "bm3", "resonant_impulsive", -6.0)])
    run_c("T2D_xjtu_res-6_nogate_vs_csgssm3",
          t2_grp[("T2D_RESONANT_IMP", "xjtu_fwd", "bm3_frozen_nogate", "resonant_impulsive", -6.0)],
          t2_grp[("T2D_RESONANT_IMP", "xjtu_fwd", "bm3_frozen_all", "resonant_impulsive", -6.0)])
    run_c("T2D_xjtu_res-6_csgssm3_vs_tcnglu",
          t2_grp[("T2D_RESONANT_IMP", "xjtu_fwd", "bm3_frozen_all", "resonant_impulsive", -6.0)],
          t2_grp[("T2D_RESONANT_IMP", "xjtu_fwd", "tcn_glu", "resonant_impulsive", -6.0)])

    print("\n=== GATED-S4D EFFICIENCY ===")
    print(json.dumps(eff_t2, indent=2))

    (RES / "tier2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved:", RES / "tier2_summary.json")

if __name__ == "__main__":
    main()
