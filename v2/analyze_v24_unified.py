"""Unified statistical analysis for Paper 9 v2.4 (U1-U4 + U3 alignment probe).

Reads strictly same-trainer / same-batch outputs from:
  - results/v24_unified_controls.jsonl (80 runs)
  - results/v24_u3_gating_alignment.json
  - results/v23_controls.jsonl (for B1 85%-source trainer cells paired with U1)

Outputs:
  - results/v24_unified_summary.json
  - results/v24_unified_summary.md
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


def paired_diffs(diffs: np.ndarray) -> dict:
    n = len(diffs)
    md = float(diffs.mean())
    sd = float(diffs.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t95 = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    t90 = float(stats.t.ppf(0.95, df=n - 1)) if n > 1 else 0.0
    p = float(2.0 * stats.t.sf(abs(md / se), df=n - 1)) if (n > 1 and se > 1e-12) else 1.0
    return {
        "n": n, "delta": round(md, 2), "sd": round(sd, 2),
        "ci95": [round(md - t95 * se, 2), round(md + t95 * se, 2)],
        "ci90": [round(md - t90 * se, 2), round(md + t90 * se, 2)],
        "p_raw": round(p, 6), "pos": int((diffs > 0).sum()), "neg": int((diffs < 0).sum()),
    }


def paired(a: dict[int, float], b: dict[int, float]) -> dict:
    seeds = sorted(set(a) & set(b))
    return paired_diffs(np.array([a[s] - b[s] for s in seeds], dtype=float))


def main() -> None:
    u_rows = load_jsonl(RES / "v24_unified_controls.jsonl")
    u3 = json.loads((RES / "v24_u3_gating_alignment.json").read_text(encoding="utf-8"))
    v23_rows = load_jsonl(RES / "v23_controls.jsonl")

    print(f"Total v24 rows: {len(u_rows)} | blocks: {dict(Counter(r['block'] for r in u_rows))}")

    # Index same-trainer 85%-source B1 + U1 cells
    sched = defaultdict(dict)
    for r in v23_rows:
        if r["block"] in ("B1_TRAJ", "B1_2X2"):
            sched[(r["dataset"], r["arm"], int(r["epochs"]), int(r["warmup_epochs"]), float(r["lr"]))][int(r["seed"])] = float(r["final_test_macro_f1"])
    for r in u_rows:
        if r["block"] == "U1_SCHEDULE":
            sched[(r["dataset"], r["arm"], int(r["epochs"]), int(r["warmup_epochs"]), float(r["lr"]))][int(r["seed"])] = float(r["final_test_macro_f1"])

    u2_2x2 = defaultdict(dict)
    u2_tcn = defaultdict(dict)
    u2_tcn_val = defaultdict(list)
    u2_tcn_lr = {}
    u2_bses = {}
    u2_bses_bands = []
    u4_pu = defaultdict(dict)

    for r in u_rows:
        blk = r["block"]
        s = int(r["seed"])
        if blk == "U2_2X2":
            u2_2x2[r["arm"]][s] = float(r["final_test_macro_f1"])
        elif blk == "U2_TCN":
            u2_tcn[r["arm"]][s] = float(r["final_test_macro_f1"])
            u2_tcn_lr[r["arm"]] = float(r["lr"])
            if r.get("val_curve"):
                u2_tcn_val[r["arm"]].append(float(r["val_curve"][-1]["val_macro_f1"]))
        elif blk == "U2_BAND_SES":
            u2_bses[s] = float(r["final_test_macro_f1"])
            u2_bses_bands.append(r.get("selected_band_hz"))
        elif blk in ("U4_PU_REAL2REAL", "U4_ORDER_SES"):
            u4_pu[(r["dataset"], r["arm"])][s] = float(r["final_test_macro_f1"])

    md = ["# Paper 9 v2.4 — Unified Control Summary (80 Runs + U3 Alignment Probe)\n"]

    # ── U1: Exact Same-Trainer Budget x Warmup x Peak LR ──
    md.append("## U1. Strictly Same-Trainer (85% Source Split) Budget × Warmup × Peak LR\n")
    md.append("| Dataset | Arm | 50ep w0 (3e-4) | 50ep w5 (3e-4) | 150ep w0 (3e-4) | 150ep w5 (3e-4) | 150ep w5 (1e-3) | ΔBudget (150w0−50w0) | ΔWarmup (50w5−50w0) | ΔLR (1e-3−3e-4) |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    u1_out = []
    for ds, arm in (("ottawa_disjoint", "s4d"), ("xjtu_fwd", "bm3_frozen_nogate")):
        c50_0 = sched[(ds, arm, 50, 0, 3e-4)]
        c50_5 = sched[(ds, arm, 50, 5, 3e-4)]
        c150_0 = sched[(ds, arm, 150, 0, 3e-4)]
        c150_5 = sched[(ds, arm, 150, 5, 3e-4)]
        c150_hi = sched[(ds, arm, 150, 5, 1e-3)]
        d_bud = paired(c150_0, c50_0)
        d_wrm = paired(c50_5, c50_0)
        d_lr = paired(c150_hi, c150_5)
        s50_0, s50_5, s150_0, s150_5, s150_hi = desc(list(c50_0.values())), desc(list(c50_5.values())), desc(list(c150_0.values())), desc(list(c150_5.values())), desc(list(c150_hi.values()))
        u1_out.append({
            "dataset": ds, "arm": arm,
            "ep50_w0_3e4": s50_0, "ep50_w5_3e4": s50_5, "ep150_w0_3e4": s150_0, "ep150_w5_3e4": s150_5, "ep150_w5_1e3": s150_hi,
            "delta_budget": d_bud, "delta_warmup": d_wrm, "delta_lr": d_lr,
        })
        md.append(
            f"| {ds} | `{arm}` | {s50_0['mean']:.2f}±{s50_0['sd']:.2f} | {s50_5['mean']:.2f}±{s50_5['sd']:.2f} | "
            f"{s150_0['mean']:.2f}±{s150_0['sd']:.2f} | {s150_5['mean']:.2f}±{s150_5['sd']:.2f} | {s150_hi['mean']:.2f}±{s150_hi['sd']:.2f} | "
            f"{d_bud['delta']:+.2f} (p={d_bud['p_raw']:.4f}) | {d_wrm['delta']:+.2f} (p={d_wrm['p_raw']:.4f}) | {d_lr['delta']:+.2f} (p={d_lr['p_raw']:.4f}) |"
        )

    # ── U2: Unified Resonant-Impulse 2x2 + Interaction + Multi-RF TCN + Band SES ──
    md.append("\n## U2. Single-Batch Unified Resonant-Impulse Benchmark (xjtu_fwd −6 dB, identical windows & injector)\n")
    md.append("### U2a. Exact 2×2 Selectivity × Gating Factorial & Per-Seed Interaction\n")
    bm3, csg, sng, fng = u2_2x2["bm3"], u2_2x2["bm3_frozen_all"], u2_2x2["bm3_selective_nogate"], u2_2x2["bm3_frozen_nogate"]
    # Interaction I = (Sel+Gate - Frozen+Gate) - (Sel+NoGate - Frozen+NoGate)
    # Negative interaction = sub-additive / redundant (keeping either suffices; removing both drops sharply)
    inter_vals = np.array([(bm3[s] - csg[s]) - (sng[s] - fng[s]) for s in range(5)], dtype=float)
    inter_st = paired_diffs(inter_vals)
    c_csg_bm3 = paired(csg, bm3)
    c_sng_bm3 = paired(sng, bm3)
    c_fng_csg = paired(fng, csg)
    c_sng_fng = paired(sng, fng)
    for lbl, mp in [("Sel+Gate (`bm3`)", bm3), ("Frozen+Gate (`CSG-SSM3`)", csg), ("Sel+NoGate (`bm3_selective_nogate`)", sng), ("Frozen+NoGate (`bm3_frozen_nogate`)", fng)]:
        st = desc(list(mp.values()))
        md.append(f"- {lbl}: **{st['mean']:.2f} ± {st['sd']:.2f}%** (95% CI `[{st['ci_lo']:.2f}, {st['ci_hi']:.2f}]`)")
    md.append(f"- Paired `CSG-SSM3 − BM3`: **{c_csg_bm3['delta']:+.2f} pp** (95% CI `{c_csg_bm3['ci95']}`, 90% CI `{c_csg_bm3['ci90']}`, $p={c_csg_bm3['p_raw']:.4f}$)")
    md.append(f"- Paired `Sel+NoGate − BM3`: **{c_sng_bm3['delta']:+.2f} pp** (95% CI `{c_sng_bm3['ci95']}`, $p={c_sng_bm3['p_raw']:.4f}$)")
    md.append(f"- Paired `Frozen+NoGate − CSG-SSM3`: **{c_fng_csg['delta']:+.2f} pp** (95% CI `{c_fng_csg['ci95']}`, $p={c_fng_csg['p_raw']:.4f}$)")
    md.append(f"- Paired `Sel+NoGate − Frozen+NoGate`: **{c_sng_fng['delta']:+.2f} pp** (95% CI `{c_sng_fng['ci95']}`, $p={c_sng_fng['p_raw']:.4f}$)")
    md.append(f"- **2×2 Interaction `(Sel+Gate − Frozen+Gate) − (Sel+NoGate − Frozen+NoGate)`**: **{inter_st['delta']:+.2f} pp** (95% CI `{inter_st['ci95']}`, $p={inter_st['p_raw']:.4f}$, {inter_st['neg']}/5 negative = sub-additive redundancy)")

    md.append("\n### U2b. Source-Val-Selected Multi-RF TCN & Band-Selected Hilbert SES-MLP (identical resonant windows)\n")
    md.append("| Arm | RF / Band | Selected LR | Source Val F1 | Target Test Macro-F1 | Δ(CSG-SSM3 − Arm) | p_raw |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    u2b_out = []
    for arm, rf_lbl in [("tcn_glu", "5.0 ms"), ("tcn_glu_med", "16.4 ms"), ("tcn_glu_wide", "53.2 ms")]:
        st = desc(list(u2_tcn[arm].values()))
        pr = paired(csg, u2_tcn[arm])
        vm = round(float(np.mean(u2_tcn_val[arm])), 2) if u2_tcn_val[arm] else None
        u2b_out.append({"arm": arm, "rf": rf_lbl, "lr": u2_tcn_lr[arm], "val_f1": vm, "test_f1": st, "csg_minus_arm": pr})
        md.append(f"| `{arm}` | {rf_lbl} | {u2_tcn_lr[arm]} | {vm:.2f} | {st['mean']:.2f}±{st['sd']:.2f} | {pr['delta']:+.2f} {pr['ci95']} | {pr['p_raw']:.4f} |")
    st_bs = desc(list(u2_bses.values()))
    pr_bs = paired(csg, u2_bses)
    u2b_out.append({"arm": "band_ses_mlp", "bands": u2_bses_bands, "test_f1": st_bs, "csg_minus_arm": pr_bs})
    md.append(f"| `band_ses_mlp` | {u2_bses_bands[0]} Hz | — | — | {st_bs['mean']:.2f}±{st_bs['sd']:.2f} | {pr_bs['delta']:+.2f} {pr_bs['ci95']} | {pr_bs['p_raw']:.4f} |")

    # ── U3: Shock Alignment & Time-Shuffled Gating Perturbation ──
    md.append("\n## U3. Shock-Timestamp Alignment & Distribution-Preserving Time-Shuffled Gating\n")
    md.append(f"- Intact `CSG-SSM3` Test Macro-F1: **{u3['intact_test_macro_f1']:.2f}%**")
    md.append(f"- Time-shuffled gating (5 permutations, identical marginal distribution): **{u3['time_shuffled_mean']:.2f} ± {u3['time_shuffled_sd']:.2f}%** (Δ = **{u3['delta_shuffled_minus_intact']:+.2f} pp**)")
    md.append("| Layer | `|y_ssm|` Shock/BG | `|silu(z)|` Shock/BG | `|y*g|` Shock/BG |")
    md.append("| :---: | :---: | :---: | :---: |")
    for l in u3["shock_vs_background_by_layer"]:
        md.append(f"| L{l['layer']} | {l['y_shock_to_bg_ratio']:.4f} | {l['g_shock_to_bg_ratio']:.4f} | {l['prod_shock_to_bg_ratio']:.4f} |")

    # ── U4: Paderborn Real->Real & Order-Normalized SES-MLP ──
    md.append("\n## U4. Paderborn Real→Real Disjoint & Speed-Normalized Order-Domain SES-MLP (0 dB AWGN)\n")
    md.append("| Split | Arm | Test Macro-F1 (mean ± SD) | 95% CI |")
    md.append("| :--- | :--- | :---: | :---: |")
    u4_out = []
    for ds, arm in [
        ("pu_same_speed_real2real", "bm3_frozen_all"),
        ("pu_same_speed_real2real", "hilbert_ses_mlp"),
        ("pu_same_bearing_speed", "order_ses_mlp"),
        ("pu_expanded_disjoint", "order_ses_mlp"),
    ]:
        st = desc(list(u4_pu[(ds, arm)].values()))
        u4_out.append({"dataset": ds, "arm": arm, "f1": st})
        md.append(f"| `{ds}` | `{arm}` | {st['mean']:.2f}±{st['sd']:.2f} | [{st['ci_lo']:.2f}, {st['ci_hi']:.2f}] |")

    out_json = {
        "total_v24_runs": len(u_rows),
        "grand_total_runs": 1183 + len(u_rows),
        "U1_schedule": u1_out,
        "U2_2x2": {
            "bm3": desc(list(bm3.values())), "csg_ssm3": desc(list(csg.values())),
            "sel_nogate": desc(list(sng.values())), "frozen_nogate": desc(list(fng.values())),
            "csg_minus_bm3": c_csg_bm3, "sng_minus_bm3": c_sng_bm3,
            "fng_minus_csg": c_fng_csg, "sng_minus_fng": c_sng_fng,
            "interaction": inter_st,
        },
        "U2_baselines": u2b_out,
        "U3_alignment": u3,
        "U4_pu": u4_out,
    }
    (RES / "v24_unified_summary.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    (RES / "v24_unified_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[OK] Wrote results/v24_unified_summary.json and results/v24_unified_summary.md")


if __name__ == "__main__":
    main()
