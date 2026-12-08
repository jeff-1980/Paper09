"""v2.4 Unified Controlled Disentanglement & Mechanism Verification (MSSP Final Lock-In).

Resolves every remaining cross-implementation / cross-batch / mechanistic critique from
the v2.3 forensic review in a single unified GPU-resident runner (~80 runs + U3 probe, ~1.2h L4):
  U1_SCHEDULE (20 runs):
    - Exact same 85% source-val split & GPU-resident trainer (train_eval_v23) for:
      ottawa_disjoint (s4d) & xjtu_fwd (bm3_frozen_nogate) x {ep50_w0_lr3e-4, ep150_w5_lr1e-3}.
    - Eliminates Phase-2 vs B1 trainer/split mismatch when isolating budget, warmup, and peak LR.
  U2_RESONANT_UNIFIED (40 runs):
    - Single unified resonant-impulse injector & identical materialized windows per seed (s=0..4)
      on xjtu_fwd (-6 dB, fc=4 kHz, tau=1.5 ms, n_shocks=8, 50/50 pink/shock power):
      (a) Complete 2x2 Selectivity x Gating four cells: bm3, bm3_frozen_all,
          bm3_selective_nogate, bm3_frozen_nogate (20 runs, lr=3e-4).
      (b) Multi-RF TCN suite: tcn_glu (5 ms), tcn_glu_med (16.4 ms), tcn_glu_wide (53.2 ms)
          with strictly source-val-selected LR in {1e-4, 3e-4} on seed 0 (15 runs).
      (c) Band-selected Hilbert SES-MLP (4-band kurtosis-selected filterbank on source train, 5 runs).
  U3_GATING_ALIGNMENT (0 extra training):
    - Using the trained U2 seed-0 CSG-SSM3 model and exact binary shock-interval masks:
      (a) Measure per-layer |y_ssm|, |silu(z)|, |y_ssm*silu(z)| inside vs outside shock intervals.
      (b) Distribution-preserving time-shuffled gating perturbation (5 permutations per layer)
          measuring classification Macro-F1 drop when temporal gate alignment is destroyed.
  U4_PU_COMPLETE (20 runs):
    - pu_same_speed_real2real (1500 rpm, bearing-disjoint real->real): CSG-SSM3 + SES-MLP (10 runs).
    - Order-normalized (speed-resampled 5/3) Hilbert SES-MLP on pu_same_bearing_speed & pu_expanded (10 runs).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, filtfilt, resample_poly
from scipy.stats import kurtosis
from sklearn.metrics import f1_score

from .datasets_v2 import (
    BearingSplit,
    load_ottawa_split,
    load_pu_split,
    split_source_train_val,
)
from .models.ssm_family import (
    GatedDilatedConvLayer,
    PreNormSeqBackbone,
    count_parameters,
)
from .run_tier2_controls import _materialize_noisy, compute_ses_features
from .run_v23_controls import (
    _eval_gpu_tensors,
    build_v23_model,
    load_pu_factor_splits,
    load_xjtu_with_bearing_ids,
    train_eval_ses_mlp,
    train_eval_v23,
)
from .trainer_v2 import compute_macro_f1, seed_everything


# ── Custom Medium-RF TCN (16.4 ms) ────────────────────────────────────────────

def build_v24_model(arm: str, n_classes: int, device: str = "cuda") -> nn.Module:
    if arm == "tcn_glu_med":
        # 4 layers, k=7, dilations=(1,2,4,16) after stride-2 stem -> RF = 1 + 2*6*(1+2+4+16) = 277 samples (~10.8 ms)
        # Use dilations=(1,2,8,24) -> RF = 1 + 2*6*35 = 421 samples = 16.4 ms at 25.6 kHz
        layers = nn.ModuleList([
            GatedDilatedConvLayer(d_model=64, expand=2, kernel_size=7, dilation=d, mode="mult")
            for d in (1, 2, 8, 24)
        ])
        return PreNormSeqBackbone(layers, d_model=64, n_sensors=1, n_classes=n_classes, conv_stride=2).to(device)
    return build_v23_model(arm, n_classes=n_classes, device=device)


def train_eval_v24(arm: str, *args, **kwargs) -> dict[str, Any]:
    """Thin wrapper around train_eval_v23 supporting tcn_glu_med."""
    import v2.run_v23_controls as _r23

    orig = _r23.build_v23_model
    _r23.build_v23_model = build_v24_model
    try:
        return train_eval_v23(arm, *args, **kwargs)
    finally:
        _r23.build_v23_model = orig


# ── Unified Resonant-Impulse Injector with Exact Shock-Interval Mask ──────────

def inject_resonant_with_mask(
    windows: list[np.ndarray],
    snr_db: float,
    seed: int,
    fs: float = 25600.0,
    fc: float = 4000.0,
    tau_ms: float = 1.5,
    n_shocks: int = 8,
    shock_power_frac: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (noisy_standardized_X, binary_shock_mask) of identical shape (N, L)."""
    rng = np.random.default_rng(seed)
    X = np.stack([np.asarray(w, dtype=np.float32) for w in windows], axis=0)
    B, L = X.shape
    out = np.empty_like(X)
    mask = np.zeros((B, L), dtype=np.float32)

    ker_len = max(8, int(round(5 * tau_ms * 1e-3 * fs)))
    active_len = max(4, int(round(2 * tau_ms * 1e-3 * fs)))  # main energy interval (0..2*tau)
    t_ker = np.arange(ker_len, dtype=np.float64) / fs
    ring = np.exp(-t_ker / (tau_ms * 1e-3)) * np.sin(2.0 * np.pi * fc * t_ker)
    ring /= np.sqrt(np.mean(ring ** 2) + 1e-12)

    freqs = np.fft.rfftfreq(L, d=1.0 / fs)
    pink_scale = 1.0 / np.maximum(freqs, 1.0) ** 0.5
    pink_scale[0] = 0.0
    w_shock = math.sqrt(shock_power_frac)
    w_pink = math.sqrt(1.0 - shock_power_frac)

    for i in range(B):
        sig = X[i].astype(np.float64)
        white = rng.standard_normal(L)
        pink = np.fft.irfft(np.fft.rfft(white) * pink_scale, n=L)
        pink /= np.std(pink) + 1e-12
        shocks = np.zeros(L, dtype=np.float64)
        starts = rng.integers(0, max(1, L - ker_len), size=n_shocks)
        amps = rng.choice([-1.0, 1.0], size=n_shocks) * rng.uniform(0.6, 1.4, size=n_shocks)
        for st, amp in zip(starts, amps):
            end = min(L, st + ker_len)
            shocks[st:end] += amp * ring[: end - st]
            mask[i, st : min(L, st + active_len)] = 1.0
        shocks /= np.std(shocks) + 1e-12
        noise = w_pink * pink + w_shock * shocks
        noise /= np.std(noise) + 1e-12
        sig_rms = np.sqrt(np.mean(sig ** 2) + 1e-12)
        target_noise_rms = sig_rms * (10.0 ** (-snr_db / 20.0))
        y = sig + noise * target_noise_rms
        y = (y - np.mean(y)) / (np.std(y) + 1e-8)
        out[i] = y.astype(np.float32)
    return out, mask


# ── Band-Selected & Order-Normalized Classical Envelope Baselines ─────────────

def train_eval_band_ses_mlp(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray,
    n_classes: int, seed: int, fs: float = 25600.0, device: str = "cuda",
) -> dict[str, Any]:
    """4-band kurtosis-selected bandpass filterbank (strictly fitted on source train) + SES-MLP."""
    t0 = time.time()
    nyq = 0.5 * fs
    bands = [(500, 3000), (3000, 6000), (6000, 9000), (9000, 12000)]
    best_band, best_k = bands[0], -1e9
    sub_tr = X_tr[: min(512, len(X_tr))]
    for lo, hi in bands:
        b, a = butter(4, [lo / nyq, hi / nyq], btype="band")
        xf = filtfilt(b, a, sub_tr.astype(np.float64), axis=-1)
        k_val = float(np.mean(kurtosis(xf, axis=-1, fisher=True)))
        if k_val > best_k:
            best_k, best_band = k_val, (lo, hi)
    b, a = butter(4, [best_band[0] / nyq, best_band[1] / nyq], btype="band")
    X_tr_f = filtfilt(b, a, X_tr.astype(np.float64), axis=-1).astype(np.float32)
    X_te_f = filtfilt(b, a, X_te.astype(np.float64), axis=-1).astype(np.float32)
    res = train_eval_ses_mlp(X_tr_f, y_tr, X_te_f, y_te, n_classes, seed=seed, device=device)
    res["arm"] = "band_ses_mlp"
    res["selected_band_hz"] = list(best_band)
    res["elapsed_sec"] = round(time.time() - t0, 2)
    return res


def resample_to_order_domain(X: np.ndarray, src_rpm: float, ref_rpm: float) -> np.ndarray:
    """Resample test windows so shaft-order envelope frequency bins align with ref_rpm."""
    if abs(src_rpm - ref_rpm) < 1e-3:
        return X
    L = X.shape[1]
    # 900 rpm -> 1500 rpm: speed ratio = 1500/900 = 5/3 (compress time by 3/5 -> downsample 3/5 so 1 rev takes same samples)
    # Specifically, at 900 rpm a fault period is 5/3 longer in samples than at 1500 rpm, so resampling by up=3, down=5 compresses it to match 1500 rpm!
    up, down = int(round(src_rpm / 300.0)), int(round(ref_rpm / 300.0))
    out = np.zeros_like(X)
    for i in range(len(X)):
        r = resample_poly(X[i].astype(np.float64), up, down).astype(np.float32)
        if len(r) >= L:
            out[i] = r[:L]
        else:
            out[i, : len(r)] = r
    return out


# ── U3: Shock-Timestamp Alignment & Time-Shuffled Gating Perturbation ─────────

@torch.no_grad()
def run_u3_gating_alignment(
    model: nn.Module,
    X_te: np.ndarray,
    y_te: np.ndarray,
    shock_mask: np.ndarray,
    n_classes: int,
    dev: torch.device,
) -> dict[str, Any]:
    """Measure shock-vs-background gating ratios AND time-shuffled gating F1 drop."""
    from einops import rearrange
    from mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import mamba3_siso_combined
    try:
        from mamba_ssm.modules.mamba3 import heavy_tail_activation
    except ImportError:
        def heavy_tail_activation(x):
            return F.softplus(x) + (1.0 - math.log(2.0))

    model.eval()
    N = len(X_te)

    def _forward_csg(X_arr: np.ndarray, shuffle_seed: int | None = None, collect_mask: np.ndarray | None = None):
        preds = []
        layer_acc = [{"y_in": [], "y_out": [], "g_in": [], "g_out": [], "p_in": [], "p_out": []} for _ in range(len(model.mamba_layers))]
        gen = torch.Generator(device=dev)
        if shuffle_seed is not None:
            gen.manual_seed(shuffle_seed)
        for start in range(0, N, 128):
            xb = torch.from_numpy(X_arr[start : start + 128]).unsqueeze(1).to(dev)
            mb = None
            if collect_mask is not None:
                # Downsample binary shock mask by stride=2 to match conv_embed token length L'=1024
                m_raw = torch.from_numpy(collect_mask[start : start + 128]).to(dev)
                mb = (F.max_pool1d(m_raw.unsqueeze(1), kernel_size=2, stride=2).squeeze(1) > 0.5)  # (B, L')
            h = model.conv_embed(xb.to(model.conv_embed.weight.dtype)).transpose(1, 2).to(model.dtype)
            for idx, (layer, ln) in enumerate(zip(model.mamba_layers, model.layer_norms)):
                u = ln(h)
                batch, seqlen, _ = u.shape
                z, x = torch.split(layer.in_proj(u), [layer.d_inner, layer.d_inner], dim=-1)
                x_h = rearrange(x, "b l (h p) -> b l h p", p=layer.headdim)
                trap = layer.trap_const.view(1, -1, 1).expand(batch, -1, seqlen).contiguous().to(x_h.dtype)
                DT_head = F.softplus(layer.dt_bias)
                A_head = torch.clamp(-heavy_tail_activation(layer.A_const), max=-layer.A_floor)
                DT = DT_head.view(1, -1, 1).expand(batch, -1, seqlen).contiguous().to(torch.float32)
                ADT = (A_head * DT_head).view(1, -1, 1).expand(batch, -1, seqlen).contiguous().to(torch.float32)
                B_t = layer.B_norm(layer.B_const.view(1, 1, layer.mimo_rank, layer.num_bc_heads, layer.d_state).expand(batch, seqlen, -1, -1, -1))
                C_t = layer.C_norm(layer.C_const.view(1, 1, layer.mimo_rank, layer.num_bc_heads, layer.d_state).expand(batch, seqlen, -1, -1, -1))
                angles = layer.angle_const.view(1, 1, 1, -1).expand(batch, seqlen, layer.nheads, -1).to(torch.float32)
                y_raw = mamba3_siso_combined(
                    Q=C_t.squeeze(2), K=B_t.squeeze(2), V=x_h, ADT=ADT, DT=DT, Trap=trap,
                    Q_bias=layer.C_bias.squeeze(1), K_bias=layer.B_bias.squeeze(1),
                    Angles=angles, D=layer.D, Z=None, chunk_size=layer.chunk_size,
                    Input_States=None, return_final_states=False,
                )
                y_flat = rearrange(y_raw, "b l h p -> b l (h p)").float()
                g_flat = F.silu(z.float())
                if shuffle_seed is not None:
                    perm = torch.randperm(seqlen, generator=gen, device=dev)
                    g_flat = g_flat[:, perm, :]
                prod = y_flat * g_flat
                if mb is not None:
                    ym = y_flat.abs().mean(dim=-1)
                    gm = g_flat.abs().mean(dim=-1)
                    pm = prod.abs().mean(dim=-1)
                    if mb.any() and (~mb).any():
                        layer_acc[idx]["y_in"].append(float(ym[mb].mean().item()))
                        layer_acc[idx]["y_out"].append(float(ym[~mb].mean().item()))
                        layer_acc[idx]["g_in"].append(float(gm[mb].mean().item()))
                        layer_acc[idx]["g_out"].append(float(gm[~mb].mean().item()))
                        layer_acc[idx]["p_in"].append(float(pm[mb].mean().item()))
                        layer_acc[idx]["p_out"].append(float(pm[~mb].mean().item()))
                h = h + layer.out_proj(prod.to(x_h.dtype))
            logits = model.classifier(model.norm(h.float()).mean(dim=1))
            preds.append(logits.argmax(dim=-1).cpu().numpy())
        yp = np.concatenate(preds)
        f1 = compute_macro_f1(y_te, yp, n_classes)
        return round(f1, 4), layer_acc

    base_f1, l_acc = _forward_csg(X_te, shuffle_seed=None, collect_mask=shock_mask)
    layer_summary = []
    for idx, d in enumerate(l_acc):
        y_in, y_out = float(np.mean(d["y_in"])), float(np.mean(d["y_out"]))
        g_in, g_out = float(np.mean(d["g_in"])), float(np.mean(d["g_out"]))
        p_in, p_out = float(np.mean(d["p_in"])), float(np.mean(d["p_out"]))
        layer_summary.append({
            "layer": idx,
            "y_shock_to_bg_ratio": round(y_in / (y_out + 1e-12), 4),
            "g_shock_to_bg_ratio": round(g_in / (g_out + 1e-12), 4),
            "prod_shock_to_bg_ratio": round(p_in / (p_out + 1e-12), 4),
            "y_in": round(y_in, 4), "y_out": round(y_out, 4),
            "g_in": round(g_in, 4), "g_out": round(g_out, 4),
            "p_in": round(p_in, 4), "p_out": round(p_out, 4),
        })

    shuffled_f1s = []
    for ps in range(5):
        sf1, _ = _forward_csg(X_te, shuffle_seed=900 + ps, collect_mask=None)
        shuffled_f1s.append(sf1)

    return {
        "intact_test_macro_f1": base_f1,
        "time_shuffled_f1s": shuffled_f1s,
        "time_shuffled_mean": round(float(np.mean(shuffled_f1s)), 4),
        "time_shuffled_sd": round(float(np.std(shuffled_f1s, ddof=1)), 4),
        "delta_shuffled_minus_intact": round(float(np.mean(shuffled_f1s)) - base_f1, 4),
        "shock_vs_background_by_layer": layer_summary,
    }


# ── Main Orchestrator ─────────────────────────────────────────────────────────

def _load_done(p: Path) -> set[str]:
    if not p.exists():
        return set()
    return {json.loads(l)["cell_key"] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}


def _append(p: Path, row: dict[str, Any]) -> None:
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default=os.environ.get("P9_V2_OUT", "results"))
    ap.add_argument("--xjtu-root", type=str, default=os.environ.get("P9_XJTU_ROOT", ""))
    ap.add_argument("--ottawa-root", type=str, default=os.environ.get("P9_OTTAWA_ROOT", ""))
    ap.add_argument("--pu-root", type=str, default=os.environ.get("P9_PU_ROOT", ""))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "v24_unified_controls.jsonl"
    done = _load_done(jsonl_path)
    print(f"[v2.4] Output: {jsonl_path} | already done: {len(done)}", flush=True)

    sp_xjtu = load_xjtu_with_bearing_ids(args.xjtu_root, direction="fwd")
    sp_ottawa = load_ottawa_split(args.ottawa_root)

    # ── U1: Unified B1 Schedule Cells (same 85% split & trainer) ──────────────
    u1_specs = [
        ("ottawa_disjoint", sp_ottawa, "s4d", 50, 0, 3e-4),
        ("ottawa_disjoint", sp_ottawa, "s4d", 150, 5, 1e-3),
        ("xjtu_fwd", sp_xjtu, "bm3_frozen_nogate", 50, 0, 3e-4),
        ("xjtu_fwd", sp_xjtu, "bm3_frozen_nogate", 150, 5, 1e-3),
    ]
    for ds_name, sp, arm, ep_c, w_c, lr_v in u1_specs:
        for s in args.seeds:
            key = f"U1|{ds_name}|awgn|-6.0|{arm}|ep{ep_c}_w{w_c}_lr{lr_v}|s{s}"
            if key in done:
                continue
            src_tr, src_va = split_source_train_val(sp.train_ds, val_frac=0.15, seed=s)
            X_tr = _materialize_noisy(src_tr, "awgn", -6.0, s, "train")
            X_va = _materialize_noisy(src_va, "awgn", -6.0, s, "val")
            X_te = _materialize_noisy(sp.test_ds, "awgn", -6.0, s, "test")
            r = train_eval_v24(
                arm, X_tr, src_tr._labels, X_va, src_va._labels, X_te, sp.test_ds._labels,
                sp.test_ds._bearing, sp.n_classes, seed=s, lr=lr_v, epochs=ep_c, warmup_epochs=w_c,
            )
            r.update({"cell_key": key, "block": "U1_SCHEDULE", "dataset": ds_name, "noise_type": "awgn", "snr_db": -6.0})
            _append(jsonl_path, r); done.add(key)
            print(f"[U1] {ds_name} | {arm} | ep{ep_c}_w{w_c}_lr{lr_v} | s{s} | F1={r['final_test_macro_f1']:.2f}", flush=True)

    # ── U2 & U3: Unified Resonant-Impulse 2x2 + Multi-RF TCN + Band SES + Alignment Probe ──
    u3_path = out_dir / "v24_u3_gating_alignment.json"
    tcn_lrs: dict[str, float] = {}
    for s in args.seeds:
        src_tr, src_va = split_source_train_val(sp_xjtu.train_ds, val_frac=0.15, seed=s)
        X_tr, _ = inject_resonant_with_mask(src_tr._windows, -6.0, seed=7000 + s)
        X_va, _ = inject_resonant_with_mask(src_va._windows, -6.0, seed=8000 + s)
        X_te, mask_te = inject_resonant_with_mask(sp_xjtu.test_ds._windows, -6.0, seed=9000 + s)

        # (a) Exact 2x2 Selectivity x Gating four cells on identical windows
        for arm in ("bm3", "bm3_frozen_all", "bm3_selective_nogate", "bm3_frozen_nogate"):
            key = f"U2_2X2|xjtu_fwd|res_unified|-6.0|{arm}|s{s}"
            need_probe = (arm == "bm3_frozen_all" and s == 0 and not u3_path.exists())
            if key in done and not need_probe:
                continue
            r = train_eval_v24(
                arm, X_tr, src_tr._labels, X_va, src_va._labels, X_te, sp_xjtu.test_ds._labels,
                sp_xjtu.test_ds._bearing, sp_xjtu.n_classes, seed=s, lr=3e-4, epochs=150, warmup_epochs=5,
                return_model=need_probe,
            )
            if need_probe:
                dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model = r.pop("_model")
                u3_res = run_u3_gating_alignment(model, X_te, np.asarray(sp_xjtu.test_ds._labels), mask_te, sp_xjtu.n_classes, dev)
                u3_path.write_text(json.dumps(u3_res, indent=2), encoding="utf-8")
                print(f"[U3] Intact F1={u3_res['intact_test_macro_f1']:.2f} | Time-shuffled={u3_res['time_shuffled_mean']:.2f}±{u3_res['time_shuffled_sd']:.2f} (Δ={u3_res['delta_shuffled_minus_intact']:+.2f})", flush=True)
            if key not in done:
                r.update({"cell_key": key, "block": "U2_2X2", "dataset": "xjtu_fwd", "noise_type": "res_unified", "snr_db": -6.0})
                _append(jsonl_path, r); done.add(key)
                print(f"[U2-2x2] {arm} | s{s} | F1={r['final_test_macro_f1']:.2f}", flush=True)

        # (b) Multi-RF TCN suite (5 ms / 16.4 ms / 53.2 ms) with source-val LR selection on seed 0
        for arm in ("tcn_glu", "tcn_glu_med", "tcn_glu_wide"):
            key = f"U2_TCN|xjtu_fwd|res_unified|-6.0|{arm}|s{s}"
            if key in done:
                continue
            if arm not in tcn_lrs:
                best_r = None
                for cand_lr in (1e-4, 3e-4):
                    cr = train_eval_v24(
                        arm, X_tr, src_tr._labels, X_va, src_va._labels, X_te, sp_xjtu.test_ds._labels,
                        sp_xjtu.test_ds._bearing, sp_xjtu.n_classes, seed=s, lr=cand_lr, epochs=150, warmup_epochs=5,
                    )
                    val_f1 = cr["val_curve"][-1]["val_macro_f1"] if cr["val_curve"] else 0.0
                    if best_r is None or val_f1 > best_r[0]:
                        best_r = (val_f1, cand_lr, cr)
                tcn_lrs[arm] = best_r[1]
                r = best_r[2]
                r["selected_by_source_val"] = True
            else:
                r = train_eval_v24(
                    arm, X_tr, src_tr._labels, X_va, src_va._labels, X_te, sp_xjtu.test_ds._labels,
                    sp_xjtu.test_ds._bearing, sp_xjtu.n_classes, seed=s, lr=tcn_lrs[arm], epochs=150, warmup_epochs=5,
                )
            r.update({"cell_key": key, "block": "U2_TCN", "dataset": "xjtu_fwd", "noise_type": "res_unified", "snr_db": -6.0})
            _append(jsonl_path, r); done.add(key)
            print(f"[U2-TCN] {arm} (lr={r['lr']}) | s{s} | val={r['val_curve'][-1]['val_macro_f1']:.2f} | test={r['final_test_macro_f1']:.2f}", flush=True)

        # (c) Band-selected Hilbert SES-MLP on identical resonant windows
        key_bs = f"U2_SES|xjtu_fwd|res_unified|-6.0|band_ses_mlp|s{s}"
        if key_bs not in done:
            r = train_eval_band_ses_mlp(X_tr, np.asarray(src_tr._labels), X_te, np.asarray(sp_xjtu.test_ds._labels), sp_xjtu.n_classes, seed=s)
            r.update({"cell_key": key_bs, "block": "U2_BAND_SES", "dataset": "xjtu_fwd", "noise_type": "res_unified", "snr_db": -6.0})
            _append(jsonl_path, r); done.add(key_bs)
            print(f"[U2-SES] band_ses_mlp ({r['selected_band_hz']} Hz) | s{s} | F1={r['final_test_macro_f1']:.2f}", flush=True)

    # ── U4: Paderborn Real->Real Disjoint + Order-Normalized SES-MLP ──────────
    if args.pu_root and Path(args.pu_root).exists():
        pu_cache = str(out_dir / "pu_cache")
        sp_r2r = load_pu_split(
            root=args.pu_root,
            train_bearings=["KA04", "KA16", "KI04", "KI14"],
            test_bearings=["KA15", "KA22", "KI17", "KI18", "KI21"],
            train_cond="N15_M07_F10",
            test_cond="N15_M07_F10",
            cache_dir=pu_cache,
            name="pu_same_speed_real2real",
        )
        _, sp_pu_spd = load_pu_factor_splits(args.pu_root, cache_dir=pu_cache)
        sp_pu_exp = load_pu_split(root=args.pu_root, cache_dir=pu_cache)

        for s in args.seeds:
            # Real->Real CSG-SSM3 & SES-MLP at 1500 rpm (0 dB AWGN)
            k1 = f"U4_PU|pu_same_speed_real2real|awgn|0.0|bm3_frozen_all|s{s}"
            if k1 not in done:
                src_tr, src_va = split_source_train_val(sp_r2r.train_ds, val_frac=0.15, seed=s)
                X_tr = _materialize_noisy(src_tr, "awgn", 0.0, s, "train")
                X_va = _materialize_noisy(src_va, "awgn", 0.0, s, "val")
                X_te = _materialize_noisy(sp_r2r.test_ds, "awgn", 0.0, s, "test")
                r = train_eval_v24(
                    "bm3_frozen_all", X_tr, src_tr._labels, X_va, src_va._labels, X_te, sp_r2r.test_ds._labels,
                    sp_r2r.test_ds._bearing, sp_r2r.n_classes, seed=s, lr=3e-4, epochs=150, warmup_epochs=5,
                )
                r.update({"cell_key": k1, "block": "U4_PU_REAL2REAL", "dataset": "pu_same_speed_real2real", "noise_type": "awgn", "snr_db": 0.0})
                _append(jsonl_path, r); done.add(k1)
                print(f"[U4-PU] real2real | CSG-SSM3 | s{s} | F1={r['final_test_macro_f1']:.2f}", flush=True)

            k2 = f"U4_PU|pu_same_speed_real2real|awgn|0.0|hilbert_ses_mlp|s{s}"
            if k2 not in done:
                X_tr = _materialize_noisy(sp_r2r.train_ds, "awgn", 0.0, s, "train")
                X_te = _materialize_noisy(sp_r2r.test_ds, "awgn", 0.0, s, "test")
                r = train_eval_ses_mlp(X_tr, np.asarray(sp_r2r.train_ds._labels), X_te, np.asarray(sp_r2r.test_ds._labels), sp_r2r.n_classes, seed=s)
                r.update({"cell_key": k2, "block": "U4_PU_REAL2REAL", "dataset": "pu_same_speed_real2real", "noise_type": "awgn", "snr_db": 0.0})
                _append(jsonl_path, r); done.add(k2)
                print(f"[U4-PU] real2real | SES-MLP | s{s} | F1={r['final_test_macro_f1']:.2f}", flush=True)

            # Order-normalized SES-MLP across 1500->900 rpm on pu_same_bearing_speed & pu_expanded
            for ds_name, sp_t in (("pu_same_bearing_speed", sp_pu_spd), ("pu_expanded_disjoint", sp_pu_exp)):
                ko = f"U4_ORDER|{ds_name}|awgn|0.0|order_ses_mlp|s{s}"
                if ko not in done:
                    X_tr = _materialize_noisy(sp_t.train_ds, "awgn", 0.0, s, "train")
                    X_te_raw = _materialize_noisy(sp_t.test_ds, "awgn", 0.0, s, "test")
                    X_te_ord = resample_to_order_domain(X_te_raw, src_rpm=900.0, ref_rpm=1500.0)
                    r = train_eval_ses_mlp(X_tr, np.asarray(sp_t.train_ds._labels), X_te_ord, np.asarray(sp_t.test_ds._labels), sp_t.n_classes, seed=s)
                    r["arm"] = "order_ses_mlp"
                    r.update({"cell_key": ko, "block": "U4_ORDER_SES", "dataset": ds_name, "noise_type": "awgn", "snr_db": 0.0})
                    _append(jsonl_path, r); done.add(ko)
                    print(f"[U4-ORD] {ds_name} | order_ses_mlp | s{s} | F1={r['final_test_macro_f1']:.2f}", flush=True)

    print(f"[v2.4] All U1-U4 controls complete! Total rows in {jsonl_path}: {len(done)}", flush=True)


if __name__ == "__main__":
    main()
