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


def main() -> None:
    rows = [json.loads(l) for l in (RES / "v23_controls.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    b2 = [r for r in rows if r["block"] == "B2_XJTU_MULTISPLIT"]

    by_key = defaultdict(dict)
    brg_eq = defaultdict(dict)
    brg_no25 = defaultdict(dict)
    for r in b2:
        k = (r["dataset"], r["noise_type"], r["arm"])
        s = int(r["seed"])
        by_key[k][s] = float(r["final_test_macro_f1"])
        pb = r["per_bearing"]
        brg_eq[k][s] = float(np.mean([v["acc_pct"] for v in pb.values()]))
        brg_no25[k][s] = float(np.mean([v["acc_pct"] for b, v in pb.items() if b != "Bearing2_5"]))

    out = {"tost_5pp": {}, "bearing_equal_weight": {}, "bearing_excl_2_5": {}}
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

    (RES / "v24_b2_tost_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
