"""Zero-compute B2 TOST (+/-5 pp) & bearing-equal-weighted sensitivity audit for v2.4."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def tost_stats(diffs: np.ndarray, margin: float = 5.0) -> dict:
    n = len(diffs)
    md = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    se = sd / math.sqrt(n)
    t90 = float(stats.t.ppf(0.95, df=n - 1))
    p_lo = float(stats.t.sf((md + margin) / se, df=n - 1)) if se > 1e-12 else 0.0
    p_hi = float(stats.t.cdf((md - margin) / se, df=n - 1)) if se > 1e-12 else 0.0
    p_tost = max(p_lo, p_hi)
    return {
        "delta": round(md, 2),
        "ci90": [round(md - t90 * se, 2), round(md + t90 * se, 2)],
        "margin": margin,
        "p_tost": round(p_tost, 5),
        "pass": bool(p_tost < 0.05),
    }


def recon_xjtu_fold3_macro_f1(pb: dict, exclude: tuple[str, ...] = ()) -> float:
    """Exact 2-class Macro-F1 reconstruction from per-bearing counts (Bearing3_4=IR, others=OR)."""
    tp0 = fn0 = tp1 = fn1 = 0.0
    for b, info in pb.items():
        if b in exclude:
            continue
        n = int(info["n"])
        correct = round(n * float(info["acc_pct"]) / 100.0)
        wrong = n - correct
        if b == "Bearing3_4":
            tp1 += correct
            fn1 += wrong
        else:
            tp0 += correct
            fn0 += wrong
    fp0, fp1 = fn1, fn0
    f1_0 = 2 * tp0 / (2 * tp0 + fp0 + fn0) if (2 * tp0 + fp0 + fn0) > 0 else 0.0
    f1_1 = 2 * tp1 / (2 * tp1 + fp1 + fn1) if (2 * tp1 + fp1 + fn1) > 0 else 0.0
    return 100.0 * 0.5 * (f1_0 + f1_1)


def main() -> None:
    rows = [json.loads(l) for l in (RES / "v23_controls.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    b2 = [r for r in rows if r["block"] == "B2_XJTU_MULTISPLIT"]

    by_key = defaultdict(dict)
    brg_eq = defaultdict(dict)
    brg_no25 = defaultdict(dict)
    f1_no25 = defaultdict(dict)
    for r in b2:
        k = (r["dataset"], r["noise_type"], r["arm"])
        s = int(r["seed"])
        by_key[k][s] = float(r["final_test_macro_f1"])
        pb = r["per_bearing"]
        brg_eq[k][s] = float(np.mean([v["acc_pct"] for v in pb.values()]))
        brg_no25[k][s] = float(np.mean([v["acc_pct"] for b, v in pb.items() if b != "Bearing2_5"]))
        if r["dataset"] == "xjtu_fold3":
            f1_no25[k][s] = recon_xjtu_fold3_macro_f1(pb, exclude=("Bearing2_5",))

    out = {"tost_5pp": {}, "bearing_equal_weight": {}, "bearing_excl_2_5": {}, "macro_f1_excl_2_5_fold3": {}}
    for ds in ("xjtu_rev", "xjtu_fold3"):
        for nt in ("awgn", "resonant_impulsive"):
            a = by_key[(ds, nt, "bm3_frozen_all")]
            b = by_key[(ds, nt, "bm3")]
            d = np.array([a[s] - b[s] for s in range(5)], dtype=float)
            out["tost_5pp"][f"{ds}|{nt}|CSG3-BM3"] = tost_stats(d, 5.0)
            for arm in ("bm3", "bm3_frozen_all", "bm3_frozen_nogate", "tcn_glu"):
                vals = [brg_eq[(ds, nt, arm)][s] for s in range(5)]
                vals_n25 = [brg_no25[(ds, nt, arm)][s] for s in range(5)]
                out["bearing_equal_weight"][f"{ds}|{nt}|{arm}"] = f"{np.mean(vals):.2f}±{np.std(vals, ddof=1):.2f}"
                out["bearing_excl_2_5"][f"{ds}|{nt}|{arm}"] = f"{np.mean(vals_n25):.2f}±{np.std(vals_n25, ddof=1):.2f}"
                if ds == "xjtu_fold3":
                    fvals = [f1_no25[(ds, nt, arm)][s] for s in range(5)]
                    out["macro_f1_excl_2_5_fold3"][f"{nt}|{arm}"] = f"{np.mean(fvals):.2f}±{np.std(fvals, ddof=1):.2f}"
            if ds == "xjtu_fold3":
                fa = [f1_no25[(ds, nt, "bm3_frozen_all")][s] for s in range(5)]
                fb = [f1_no25[(ds, nt, "bm3")][s] for s in range(5)]
                fd = np.array(fa) - np.array(fb)
                _, p_f = stats.ttest_rel(fa, fb)
                out["macro_f1_excl_2_5_fold3"][f"{nt}|CSG3-BM3"] = {
                    "delta": round(float(fd.mean()), 2),
                    "sd": round(float(fd.std(ddof=1)), 2),
                    "p": round(float(p_f), 5),
                    "per_seed": [round(float(x), 2) for x in fd],
                }

    # Leave-one-outer-race-bearing-out sensitivity on xjtu_fold3 resonant impulses
    loo = {}
    for ex in ("Bearing2_5", "Bearing1_2", "Bearing1_3", "Bearing2_4", "Bearing3_5"):
        bm = [recon_xjtu_fold3_macro_f1(r["per_bearing"], (ex,)) for r in b2 if r["dataset"] == "xjtu_fold3" and r["noise_type"] == "resonant_impulsive" and r["arm"] == "bm3"]
        cs = [recon_xjtu_fold3_macro_f1(r["per_bearing"], (ex,)) for r in b2 if r["dataset"] == "xjtu_fold3" and r["noise_type"] == "resonant_impulsive" and r["arm"] == "bm3_frozen_all"]
        d = np.array(cs) - np.array(bm)
        loo[ex] = {"delta": round(float(d.mean()), 2), "sd": round(float(d.std(ddof=1)), 2)}
    out["xjtu_fold3_res_loo_or"] = loo

    # Phase 2 direct model-gap shifts between Protocol A (common_recipe) and Protocol B (per_arm_tuned) at -6 dB AWGN
    p2 = [json.loads(l) for l in (RES / "phase2_dual_protocol.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    gap_shifts = {}
    for ds, weak, ref in (("ottawa_disjoint", "s4d", "bm3"), ("xjtu_fwd", "bm3_frozen_nogate", "bm3")):
        gaps = {}
        for prot in ("common_recipe", "per_arm_tuned"):
            w = {r["seed"]: r["final_test_macro_f1"] for r in p2 if r["dataset"] == ds and r["protocol"] == prot and r["eval_snr_db"] == -6.0 and r["arm"] == weak}
            rf = {r["seed"]: r["final_test_macro_f1"] for r in p2 if r["dataset"] == ds and r["protocol"] == prot and r["eval_snr_db"] == -6.0 and r["arm"] == ref}
            gaps[prot] = np.array([w[s] - rf[s] for s in sorted(w)], dtype=float)
        sh = gaps["per_arm_tuned"] - gaps["common_recipe"]
        m = float(sh.mean())
        se = float(sh.std(ddof=1) / math.sqrt(len(sh)))
        tc = float(stats.t.ppf(0.975, df=len(sh) - 1))
        _, p_sh = stats.ttest_1samp(sh, 0.0)
        sh_no0 = sh[1:]
        m_no0 = float(sh_no0.mean())
        se_no0 = float(sh_no0.std(ddof=1) / math.sqrt(len(sh_no0)))
        tc_no0 = float(stats.t.ppf(0.975, df=len(sh_no0) - 1))
        gap_shifts[f"{ds}|{weak}-{ref}"] = {
            "protA_gap": round(float(gaps["common_recipe"].mean()), 2),
            "protB_gap": round(float(gaps["per_arm_tuned"].mean()), 2),
            "shift": round(m, 2),
            "ci95": [round(m - tc * se, 2), round(m + tc * se, 2)],
            "p_raw": round(float(p_sh), 5),
            "shift_seeds_1_to_4": round(m_no0, 2),
            "ci95_seeds_1_to_4": [round(m_no0 - tc_no0 * se_no0, 2), round(m_no0 + tc_no0 * se_no0, 2)],
        }
    out["phase2_model_gap_shifts_m6db"] = gap_shifts

    (RES / "v24_b2_tost_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
