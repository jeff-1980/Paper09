"""Stage B Targeted Controls for Paper 9 v2.3 (MSSP Major Revision).

Five self-contained, atomic-JSONL resumable experimental blocks (~245 runs, ~1-1.5h on L4):
  B1_DYNAMICS:
    - Controlled same-trajectory checkpoints (ep 50/100/150) at fixed lr=3e-4 (w=5)
      on ottawa_disjoint & xjtu_fwd (-6 dB AWGN) for bm3, bm3_frozen_all, bm3_frozen_nogate, s4d.
    - 2x2 budget (50 vs 150) x warmup (0 vs 5) isolation on budget-sensitive arms.
    - Records full source-val convergence curves on BOTH Ottawa and XJTU-SY.
  B2_XJTU_MULTISPLIT:
    - Prespecified additional bearing-disjoint XJTU-SY splits: xjtu_rev (4->4, 2 source IR bearings)
      and xjtu_fold3 (5->6 across all 3 speeds, evaluating held-out Bearing3_4).
    - Core 4 arms (bm3, bm3_frozen_all, bm3_frozen_nogate, tcn_glu) x {awgn -6 dB, resonant_imp -6 dB}.
    - Logs per-bearing accuracy AND per-class (OR vs IR) F1 for every run.
  B3_2X2_AND_PROBE:
    - bm3_selective_nogate (Selectivity=On, Gating=Off) completing the exact 2x2 factorial table
      on ottawa_disjoint (awgn -6, pink_impulsive -6) & xjtu_fwd (awgn -6, resonant_imp -6).
    - Direct forward-activation probe measuring std(y_ssm), std(silu(z)), std(y_ssm*silu(z)),
      and impulse-to-clean variance/crest-factor ratios on trained CSG-SSM3 models.
  B4_RF_AND_SENS:
    - Wide-receptive-field tcn_glu_wide (k=9, dilations=1,4,16,64 -> RF=53.2 ms at 25.6 kHz)
      vs CSG-SSM3 on xjtu_fwd (awgn -6, pink_impulsive -6, resonant_imp -6).
    - Resonant-impulse sensitivity sweep across 2 alternative shock regimes:
      res_fast (fc=2 kHz, tau=0.5 ms, n_shocks=12, shock_frac=0.7) and
      res_heavy (fc=6 kHz, tau=3.0 ms, n_shocks=4, shock_frac=0.3).
  B5_PU_FACTORS:
    - Paderborn compound-shift disentanglement:
      (a) pu_same_speed_art2real (N15_M07_F10 artificial -> real, same 1500 rpm)
      (b) pu_same_bearing_speed (same real bearings, 1500 -> 900 rpm)
      evaluated with bm3_frozen_all and hilbert_ses_mlp (0 dB AWGN).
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
from scipy.signal import hilbert
from sklearn.metrics import f1_score

from .datasets_v2 import (
    BearingSplit,
    SimpleBearingDataset,
    assert_bearing_disjoint,
    load_ottawa_split,
    load_pu_split,
    load_xjtu_split,
    split_source_train_val,
)
from .models.ssm_family import (
    GatedDilatedConvLayer,
    PreNormSeqBackbone,
    build_v2_model,
    count_parameters,
)
from .noise_regimes import V2NoisyDataset
from .run_tier2_controls import (
    _materialize_noisy,
    compute_ses_features,
)
from .trainer_v2 import (
    _make_balanced_sampler,
    compute_macro_f1,
    compute_per_bearing_accuracy,
    seed_everything,
)


# ── Custom v2.3 Models ────────────────────────────────────────────────────────

def _patch_mamba3_nogate(layer: nn.Module) -> nn.Module:
    """Wrap an official Mamba3 layer so mamba3_siso_combined is called with Z=None."""
    import mamba_ssm.modules.mamba3 as m3_mod

    orig_forward = layer.forward

    def _nogate_forward(u, *args, **kwargs):
        orig_fn = m3_mod.mamba3_siso_combined

        def _wrapped_siso(*a, **kw):
            kw["Z"] = None
            return orig_fn(*a, **kw)

        m3_mod.mamba3_siso_combined = _wrapped_siso
        try:
            return orig_forward(u, *args, **kwargs)
        finally:
            m3_mod.mamba3_siso_combined = orig_fn

    layer.forward = _nogate_forward
    return layer


def build_v23_model(arm: str, n_classes: int, device: str = "cuda") -> nn.Module:
    if arm == "bm3_selective_nogate":
        model = build_v2_model("bm3", n_classes=n_classes, device=device)
        for layer in model.mamba_layers:
            _patch_mamba3_nogate(layer)
        return model
    if arm == "tcn_glu_wide":
        # 4 layers, k=9, dilations=(1,4,16,64) after stride-2 stem -> RF = 1 + 2*8*(1+4+16+64) = 1361 samples = 53.2 ms
        layers = nn.ModuleList([
            GatedDilatedConvLayer(d_model=64, expand=2, kernel_size=9, dilation=d, mode="mult")
            for d in (1, 4, 16, 64)
        ])
        return PreNormSeqBackbone(layers, d_model=64, n_sensors=1, n_classes=n_classes, conv_stride=2).to(device)
    return build_v2_model(arm, n_classes=n_classes, device=device)


# ── Parameterized Resonant-Impulse Noise ──────────────────────────────────────

def inject_resonant_impulse_param(
    windows: list[np.ndarray],
    snr_db: float,
    seed: int,
    fs: float = 25600.0,
    fc: float = 4000.0,
    tau_ms: float = 1.5,
    n_shocks: int = 8,
    shock_power_frac: float = 0.5,
) -> np.ndarray:
    """1/f pink background + damped sinusoidal resonant impulses with explicit power split."""
    rng = np.random.default_rng(seed)
    X = np.stack([np.asarray(w, dtype=np.float32) for w in windows], axis=0)
    B, L = X.shape
    out = np.empty_like(X)
    t_ker = np.arange(max(8, int(round(5 * tau_ms * 1e-3 * fs))), dtype=np.float64) / fs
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
        starts = rng.integers(0, max(1, L - len(ring)), size=n_shocks)
        amps = rng.choice([-1.0, 1.0], size=n_shocks) * rng.uniform(0.6, 1.4, size=n_shocks)
        for st, amp in zip(starts, amps):
            end = min(L, st + len(ring))
            shocks[st:end] += amp * ring[: end - st]
        shocks /= np.std(shocks) + 1e-12
        noise = w_pink * pink + w_shock * shocks
        noise /= np.std(noise) + 1e-12
        sig_rms = np.sqrt(np.mean(sig ** 2) + 1e-12)
        target_noise_rms = sig_rms * (10.0 ** (-snr_db / 20.0))
        y = sig + noise * target_noise_rms
        y = (y - np.mean(y)) / (np.std(y) + 1e-8)
        out[i] = y.astype(np.float32)
    return out


def train_eval_ses_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    n_classes: int,
    seed: int,
    device: str = "cuda",
) -> dict[str, Any]:
    """Classical Hilbert Squared Envelope Spectrum + 1-hidden-layer MLP (source-only fitted)."""
    t0 = time.time()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    seed_everything(seed)
    F_tr = compute_ses_features(X_tr)
    F_te = compute_ses_features(X_te)
    mu, sd = F_tr.mean(0, keepdims=True), F_tr.std(0, keepdims=True) + 1e-6
    F_tr, F_te = (F_tr - mu) / sd, (F_te - mu) / sd
    clf = nn.Sequential(
        nn.Linear(F_tr.shape[1], 128), nn.GELU(), nn.Dropout(0.2),
        nn.Linear(128, n_classes),
    ).to(dev)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-2)
    xt = torch.from_numpy(F_tr).to(dev)
    yt_t = torch.tensor(y_tr, dtype=torch.long, device=dev)
    for _ in range(150):
        opt.zero_grad()
        loss = F.cross_entropy(clf(xt), yt_t)
        loss.backward()
        opt.step()
    clf.eval()
    with torch.no_grad():
        preds = clf(torch.from_numpy(F_te).to(dev)).argmax(dim=-1).cpu().numpy()
    f1 = 100.0 * float(f1_score(y_te, preds, average="macro"))
    return {
        "arm": "hilbert_ses_mlp",
        "n_params": count_parameters(clf),
        "seed": seed,
        "final_test_macro_f1": round(f1, 4),
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ── Additional Bearing-Disjoint Splits (B2 & B5) ──────────────────────────────

def _build_xjtu_per_bearing(root: str, bearings: list[str]) -> SimpleBearingDataset:
    """Load each XJTU physical bearing separately so every window carries its exact bearing ID."""
    from bearmamba3.data_xjtu import XJTUDataset

    ws, ys, rs, bs = [], [], [], []
    for b in bearings:
        ds = XJTUDataset(root, bearings=[b])
        ws.extend(ds._windows)
        ys.extend(ds._labels)
        rs.extend(ds._rpms)
        bs.extend([b] * len(ds._labels))
    return SimpleBearingDataset(ws, ys, rs, bs, n_classes=2)


def load_xjtu_fold3(root: str) -> BearingSplit:
    """Prespecified 3rd bearing-disjoint XJTU-SY split spanning all 3 conditions.

    Train (5 bearings, 3 OR + 2 IR): Bearing1_1, Bearing2_2, Bearing3_1, Bearing2_1, Bearing3_3
    Test  (6 bearings, 5 OR + 1 IR): Bearing1_2, Bearing1_3, Bearing2_4, Bearing2_5, Bearing3_5, Bearing3_4
    """
    tr_b = ["Bearing1_1", "Bearing2_2", "Bearing3_1", "Bearing2_1", "Bearing3_3"]
    te_b = ["Bearing1_2", "Bearing1_3", "Bearing2_4", "Bearing2_5", "Bearing3_5", "Bearing3_4"]
    tr, te = _build_xjtu_per_bearing(root, tr_b), _build_xjtu_per_bearing(root, te_b)
    assert_bearing_disjoint(tr, te)
    return BearingSplit(
        name="xjtu_fold3",
        train_ds=tr,
        test_ds=te,
        n_classes=2,
        is_bearing_disjoint=True,
        notes="XJTU-SY prespecified 3rd physical bearing split (all 3 speeds, Bearing3_4 held-out IR).",
    )


def load_xjtu_with_bearing_ids(root: str, direction: str = "fwd") -> BearingSplit:
    c2 = ["Bearing2_1", "Bearing2_2", "Bearing2_4", "Bearing2_5"]
    c3 = ["Bearing3_1", "Bearing3_3", "Bearing3_4", "Bearing3_5"]
    tr_b, te_b = (c2, c3) if direction == "fwd" else (c3, c2)
    tr, te = _build_xjtu_per_bearing(root, tr_b), _build_xjtu_per_bearing(root, te_b)
    assert_bearing_disjoint(tr, te)
    return BearingSplit(
        name=f"xjtu_{direction}",
        train_ds=tr,
        test_ds=te,
        n_classes=2,
        is_bearing_disjoint=True,
        notes=f"XJTU-SY {direction} with exact per-window physical bearing IDs.",
    )


def load_pu_factor_splits(root: str, cache_dir: str | None = None) -> tuple[BearingSplit, BearingSplit]:
    """Two diagnostic PU factor splits isolating damage-origin shift vs speed shift."""
    pu_art = ["KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KI01", "KI03", "KI05", "KI07", "KI08"]
    pu_real = ["KA04", "KA15", "KA16", "KA22", "KI04", "KI14", "KI17", "KI18", "KI21"]
    s_art2real = load_pu_split(
        root=root,
        train_bearings=pu_art,
        test_bearings=pu_real,
        train_cond="N15_M07_F10",
        test_cond="N15_M07_F10",
        cache_dir=cache_dir,
        name="pu_same_speed_art2real",
    )
    s_speed = load_pu_split(
        root=root,
        train_bearings=pu_real,
        test_bearings=pu_real,
        train_cond="N15_M07_F10",
        test_cond="N09_M07_F10",
        cache_dir=cache_dir,
        name="pu_same_bearing_speed",
    )
    return s_art2real, s_speed


# ── Unified Training Helper with Checkpoints & Per-Class / Per-Bearing Metrics ─

class _ArrayDS(torch.utils.data.Dataset):
    def __init__(self, X: np.ndarray, y: list[int]):
        self.X = torch.from_numpy(X).unsqueeze(1)  # (N, 1, L)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def compute_per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict[str, float]:
    out = {}
    for c in range(n_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        out[f"c{c}"] = round(100.0 * (2.0 * tp / denom if denom > 0 else 0.0), 3)
    return out


@torch.no_grad()
def _eval_gpu_tensors(
    model: nn.Module,
    X_gpu: torch.Tensor,
    y_np: np.ndarray,
    n_classes: int,
    use_bf16: bool = False,
    batch_size: int = 256,
):
    model.eval()
    preds = []
    N = X_gpu.shape[0]
    for start in range(0, N, batch_size):
        xb = X_gpu[start : start + batch_size]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(xb)
            if isinstance(logits, tuple):
                logits = logits[0]
        preds.append(logits.argmax(dim=-1).cpu().numpy())
    yp = np.concatenate(preds)
    return compute_macro_f1(y_np, yp, n_classes), y_np, yp


def train_eval_v23(
    arm: str,
    X_tr: np.ndarray,
    y_tr: list[int],
    X_va: np.ndarray | None,
    y_va: list[int] | None,
    X_te: np.ndarray,
    y_te: list[int],
    te_bearings: list[str],
    n_classes: int,
    seed: int,
    lr: float = 3e-4,
    epochs: int = 150,
    warmup_epochs: int = 5,
    checkpoint_epochs: tuple[int, ...] = (),
    device: str = "cuda",
    return_model: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    seed_everything(seed)
    model = build_v23_model(arm, n_classes=n_classes, device=str(dev))
    n_params = count_parameters(model)

    # Pre-stage all window tensors directly on GPU VRAM (eliminates CPU DataLoader bottleneck)
    X_tr_gpu = torch.from_numpy(np.ascontiguousarray(X_tr)).unsqueeze(1).to(dev)
    y_tr_gpu = torch.tensor(y_tr, dtype=torch.long, device=dev)
    X_va_gpu = torch.from_numpy(np.ascontiguousarray(X_va)).unsqueeze(1).to(dev) if X_va is not None else None
    y_va_np = np.asarray(y_va, dtype=np.int64) if y_va is not None else None
    X_te_gpu = torch.from_numpy(np.ascontiguousarray(X_te)).unsqueeze(1).to(dev)
    y_te_np = np.asarray(y_te, dtype=np.int64)

    from collections import Counter
    counts = Counter(y_tr)
    probs = torch.tensor([1.0 / counts[y] for y in y_tr], dtype=torch.float32, device=dev)
    probs = probs / probs.sum()
    N_tr = len(y_tr)
    batch_size = 64
    use_bf16 = (dev.type == "cuda") and (arm != "s4d")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def lr_lambda(ep: int) -> float:
        if warmup_epochs > 0 and ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    crit = nn.CrossEntropyLoss()

    val_curve = []
    ckpt_metrics: dict[str, dict[str, float]] = {}
    ckpt_set = set(checkpoint_epochs)

    for ep in range(epochs):
        model.train()
        idx = torch.multinomial(probs, num_samples=N_tr, replacement=True)
        for start in range(0, N_tr, batch_size):
            bi = idx[start : start + batch_size]
            xb = X_tr_gpu[bi]
            yb = y_tr_gpu[bi]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(xb)
                if isinstance(logits, tuple):
                    logits = logits[0]
                loss = crit(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        ep1 = ep + 1
        if X_va_gpu is not None and (ep1 % 10 == 0 or ep1 in ckpt_set or ep1 == epochs):
            vf1, _, _ = _eval_gpu_tensors(model, X_va_gpu, y_va_np, n_classes, use_bf16=use_bf16)
            val_curve.append({"epoch": ep1, "val_macro_f1": round(vf1, 3)})
        if ep1 in ckpt_set:
            tf1, _, _ = _eval_gpu_tensors(model, X_te_gpu, y_te_np, n_classes, use_bf16=use_bf16)
            vf1_c = val_curve[-1]["val_macro_f1"] if (X_va_gpu is not None and val_curve and val_curve[-1]["epoch"] == ep1) else None
            ckpt_metrics[f"ep{ep1}"] = {"test_macro_f1": round(tf1, 4), "val_macro_f1": vf1_c}

    final_f1, yt, yp = _eval_gpu_tensors(model, X_te_gpu, y_te_np, n_classes, use_bf16=use_bf16)
    res = {
        "arm": arm,
        "n_params": n_params,
        "seed": seed,
        "lr": lr,
        "epochs": epochs,
        "warmup_epochs": warmup_epochs,
        "final_test_macro_f1": round(final_f1, 4),
        "per_class_f1": compute_per_class_f1(yt, yp, n_classes),
        "per_bearing": compute_per_bearing_accuracy(yt, yp, te_bearings),
        "checkpoints": ckpt_metrics,
        "val_curve": val_curve,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    if return_model:
        res["_model"] = model
    return res


# ── B3 Forward Gating Activation Probe ────────────────────────────────────────

@torch.no_grad()
def run_gating_probe(model: nn.Module, batches: dict[str, np.ndarray], dev: torch.device) -> dict[str, Any]:
    """Directly measure y_ssm, silu(z), and y_ssm * silu(z) std & crest factor per layer."""
    from einops import rearrange
    from mamba_ssm.ops.triton.mamba3.mamba3_siso_combined import mamba3_siso_combined
    try:
        from mamba_ssm.modules.mamba3 import heavy_tail_activation
    except ImportError:
        def heavy_tail_activation(x):
            return F.softplus(x) + (1.0 - math.log(2.0))

    model.eval()
    probe_out: dict[str, Any] = {}
    for cond_name, X_arr in batches.items():
        xb = torch.from_numpy(X_arr[:128]).unsqueeze(1).to(dev)
        h = model.conv_embed(xb.to(model.conv_embed.weight.dtype))
        h = h.transpose(1, 2).to(model.dtype)
        layer_stats = []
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
            B = layer.B_norm(layer.B_const.view(1, 1, layer.mimo_rank, layer.num_bc_heads, layer.d_state).expand(batch, seqlen, -1, -1, -1))
            C = layer.C_norm(layer.C_const.view(1, 1, layer.mimo_rank, layer.num_bc_heads, layer.d_state).expand(batch, seqlen, -1, -1, -1))
            angles = layer.angle_const.view(1, 1, 1, -1).expand(batch, seqlen, layer.nheads, -1).to(torch.float32)
            y_raw = mamba3_siso_combined(
                Q=C.squeeze(2), K=B.squeeze(2), V=x_h, ADT=ADT, DT=DT, Trap=trap,
                Q_bias=layer.C_bias.squeeze(1), K_bias=layer.B_bias.squeeze(1),
                Angles=angles, D=layer.D, Z=None, chunk_size=layer.chunk_size,
                Input_States=None, return_final_states=False,
            )
            y_flat = rearrange(y_raw, "b l h p -> b l (h p)").float()
            g_flat = F.silu(z.float())
            prod = y_flat * g_flat

            def _stats(t: torch.Tensor) -> dict[str, float]:
                rms = float(torch.sqrt(t.pow(2).mean() + 1e-12).item())
                peak = float(t.abs().amax(dim=1).mean().item())
                return {
                    "std": round(float(t.std().item()), 5),
                    "rms": round(rms, 5),
                    "mean_abs": round(float(t.abs().mean().item()), 5),
                    "crest": round(peak / (rms + 1e-12), 4),
                    "frac_neg": round(float((t < 0).float().mean().item()), 4),
                }

            layer_stats.append({
                "layer": idx,
                "y_ssm": _stats(y_flat),
                "silu_z": _stats(g_flat),
                "gated_prod": _stats(prod),
            })
            h = h + layer.out_proj(prod.to(x_h.dtype))
        probe_out[cond_name] = layer_stats
    return probe_out


# ── Main Orchestrator ─────────────────────────────────────────────────────────

def _load_done_keys(jsonl_path: Path) -> set[str]:
    if not jsonl_path.exists():
        return set()
    keys = set()
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            keys.add(json.loads(line)["cell_key"])
    return keys


def _append_row(jsonl_path: Path, row: dict[str, Any]) -> None:
    with jsonl_path.open("a", encoding="utf-8") as f:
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
    ap.add_argument("--blocks", type=str, nargs="+", default=["B1", "B2", "B3", "B4", "B5"])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "v23_controls.jsonl"
    done = _load_done_keys(jsonl_path)
    print(f"[v2.3] Output: {jsonl_path} | already done: {len(done)} cells")

    splits: dict[str, BearingSplit] = {}
    if args.xjtu_root and Path(args.xjtu_root).exists():
        splits["xjtu_fwd"] = load_xjtu_with_bearing_ids(args.xjtu_root, direction="fwd")
        splits["xjtu_rev"] = load_xjtu_with_bearing_ids(args.xjtu_root, direction="rev")
        splits["xjtu_fold3"] = load_xjtu_fold3(args.xjtu_root)
    if args.ottawa_root and Path(args.ottawa_root).exists():
        splits["ottawa_disjoint"] = load_ottawa_split(args.ottawa_root)
    if args.pu_root and Path(args.pu_root).exists():
        s_art, s_spd = load_pu_factor_splits(args.pu_root, cache_dir=str(out_dir / "pu_cache"))
        splits["pu_same_speed_art2real"] = s_art
        splits["pu_same_bearing_speed"] = s_spd
    print(f"[v2.3] Loaded splits: {list(splits.keys())}")

    # ── B1: Controlled Training Dynamics (Same-Trajectory + 2x2 Budget x Warmup) ──
    if "B1" in args.blocks:
        for ds_name in ("ottawa_disjoint", "xjtu_fwd"):
            if ds_name not in splits:
                continue
            sp = splits[ds_name]
            # (a) Same-trajectory checkpoints at ep 50/100/150 with fixed lr=3e-4, w=5
            for arm in ("bm3", "bm3_frozen_all", "bm3_frozen_nogate", "s4d"):
                for s in args.seeds:
                    key = f"B1_TRAJ|{ds_name}|awgn|-6.0|{arm}|ep150_w5_lr3e-4|s{s}"
                    if key in done:
                        continue
                    src_tr, src_va = split_source_train_val(sp.train_ds, val_frac=0.15, seed=s)
                    X_tr = _materialize_noisy(src_tr, "awgn", -6.0, s, "train")
                    X_va = _materialize_noisy(src_va, "awgn", -6.0, s, "val")
                    X_te = _materialize_noisy(sp.test_ds, "awgn", -6.0, s, "test")
                    r = train_eval_v23(
                        arm, X_tr, src_tr._labels, X_va, src_va._labels, X_te, sp.test_ds._labels,
                        sp.test_ds._bearing, sp.n_classes, seed=s, lr=3e-4, epochs=150, warmup_epochs=5,
                        checkpoint_epochs=(50, 100, 150),
                    )
                    r.update({"cell_key": key, "block": "B1_TRAJ", "dataset": ds_name, "noise_type": "awgn", "snr_db": -6.0})
                    _append_row(jsonl_path, r); done.add(key)
                    print(f"[B1-TRAJ] {ds_name} | {arm} | s{s} | ep50={r['checkpoints']['ep50']['test_macro_f1']:.2f} ep100={r['checkpoints']['ep100']['test_macro_f1']:.2f} ep150={r['final_test_macro_f1']:.2f}", flush=True)

            # (b) 2x2 budget (50/150) x warmup (0/5) isolation on budget-sensitive arms
            b1_arms = ("s4d", "bm3_frozen_nogate")
            for arm in b1_arms:
                for ep_cnt, w_cnt in ((50, 5), (150, 0)):
                    for s in args.seeds:
                        key = f"B1_2X2|{ds_name}|awgn|-6.0|{arm}|ep{ep_cnt}_w{w_cnt}_lr3e-4|s{s}"
                        if key in done:
                            continue
                        src_tr, src_va = split_source_train_val(sp.train_ds, val_frac=0.15, seed=s)
                        X_tr = _materialize_noisy(src_tr, "awgn", -6.0, s, "train")
                        X_va = _materialize_noisy(src_va, "awgn", -6.0, s, "val")
                        X_te = _materialize_noisy(sp.test_ds, "awgn", -6.0, s, "test")
                        r = train_eval_v23(
                            arm, X_tr, src_tr._labels, X_va, src_va._labels, X_te, sp.test_ds._labels,
                            sp.test_ds._bearing, sp.n_classes, seed=s, lr=3e-4, epochs=ep_cnt, warmup_epochs=w_cnt,
                        )
                        r.update({"cell_key": key, "block": "B1_2X2", "dataset": ds_name, "noise_type": "awgn", "snr_db": -6.0})
                        _append_row(jsonl_path, r); done.add(key)
                        print(f"[B1-2x2] {ds_name} | {arm} | ep{ep_cnt}_w{w_cnt} | s{s} | F1={r['final_test_macro_f1']:.2f}", flush=True)

    # ── B2: XJTU-SY Multi-Physical-Bearing Splits (Reverse 4<-4 + Fold 3) ─────
    if "B2" in args.blocks:
        lr_map = {"bm3": 3e-4, "bm3_frozen_all": 3e-4, "bm3_frozen_nogate": 3e-4, "tcn_glu": 1e-4}
        for ds_name in ("xjtu_rev", "xjtu_fold3"):
            if ds_name not in splits:
                continue
            sp = splits[ds_name]
            for ntype in ("awgn", "resonant_impulsive"):
                for arm, lr_v in lr_map.items():
                    for s in args.seeds:
                        key = f"B2_XJTU|{ds_name}|{ntype}|-6.0|{arm}|s{s}"
                        if key in done:
                            continue
                        src_tr, src_va = split_source_train_val(sp.train_ds, val_frac=0.15, seed=s)
                        if ntype == "awgn":
                            X_tr = _materialize_noisy(src_tr, "awgn", -6.0, s, "train")
                            X_va = _materialize_noisy(src_va, "awgn", -6.0, s, "val")
                            X_te = _materialize_noisy(sp.test_ds, "awgn", -6.0, s, "test")
                        else:
                            X_tr = inject_resonant_impulse_param(src_tr._windows, -6.0, seed=1000 + s)
                            X_va = inject_resonant_impulse_param(src_va._windows, -6.0, seed=2000 + s)
                            X_te = inject_resonant_impulse_param(sp.test_ds._windows, -6.0, seed=3000 + s)
                        r = train_eval_v23(
                            arm, X_tr, src_tr._labels, X_va, src_va._labels, X_te, sp.test_ds._labels,
                            sp.test_ds._bearing, sp.n_classes, seed=s, lr=lr_v, epochs=150, warmup_epochs=5,
                        )
                        r.update({"cell_key": key, "block": "B2_XJTU_MULTISPLIT", "dataset": ds_name, "noise_type": ntype, "snr_db": -6.0})
                        _append_row(jsonl_path, r); done.add(key)
                        print(f"[B2] {ds_name} | {ntype} | {arm} | s{s} | F1={r['final_test_macro_f1']:.2f} | cls={r['per_class_f1']}", flush=True)

    # ── B3: bm3_selective_nogate (Complete 2x2) + Gating Activation Probe ─────
    if "B3" in args.blocks:
        b3_configs = [
            ("ottawa_disjoint", "awgn", 1e-3),
            ("ottawa_disjoint", "pink_impulsive", 1e-3),
            ("xjtu_fwd", "awgn", 3e-4),
            ("xjtu_fwd", "resonant_impulsive", 3e-4),
        ]
        for ds_name, ntype, lr_v in b3_configs:
            if ds_name not in splits:
                continue
            sp = splits[ds_name]
            for s in args.seeds:
                key = f"B3_SEL_NOGATE|{ds_name}|{ntype}|-6.0|bm3_selective_nogate|s{s}"
                if key in done:
                    continue
                src_tr, src_va = split_source_train_val(sp.train_ds, val_frac=0.15, seed=s)
                if ntype == "resonant_impulsive":
                    X_tr = inject_resonant_impulse_param(src_tr._windows, -6.0, seed=1000 + s)
                    X_va = inject_resonant_impulse_param(src_va._windows, -6.0, seed=2000 + s)
                    X_te = inject_resonant_impulse_param(sp.test_ds._windows, -6.0, seed=3000 + s)
                else:
                    X_tr = _materialize_noisy(src_tr, ntype, -6.0, s, "train")
                    X_va = _materialize_noisy(src_va, ntype, -6.0, s, "val")
                    X_te = _materialize_noisy(sp.test_ds, ntype, -6.0, s, "test")
                r = train_eval_v23(
                    "bm3_selective_nogate", X_tr, src_tr._labels, X_va, src_va._labels, X_te, sp.test_ds._labels,
                    sp.test_ds._bearing, sp.n_classes, seed=s, lr=lr_v, epochs=150, warmup_epochs=5,
                )
                r.update({"cell_key": key, "block": "B3_SEL_NOGATE", "dataset": ds_name, "noise_type": ntype, "snr_db": -6.0})
                _append_row(jsonl_path, r); done.add(key)
                print(f"[B3-2x2] {ds_name} | {ntype} | sel_nogate | s{s} | F1={r['final_test_macro_f1']:.2f}", flush=True)

        # Direct forward gating activation probe (saved to v23_gating_probe.json)
        probe_path = out_dir / "v23_gating_probe.json"
        if not probe_path.exists():
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            probe_results = {}
            for ds_name, train_nt, lr_v in (("xjtu_fwd", "resonant_impulsive", 3e-4), ("ottawa_disjoint", "awgn", 1e-3)):
                if ds_name not in splits:
                    continue
                sp = splits[ds_name]
                src_tr, src_va = split_source_train_val(sp.train_ds, val_frac=0.15, seed=0)
                if train_nt == "resonant_impulsive":
                    X_tr = inject_resonant_impulse_param(src_tr._windows, -6.0, seed=1000)
                    X_va = inject_resonant_impulse_param(src_va._windows, -6.0, seed=2000)
                    X_te = inject_resonant_impulse_param(sp.test_ds._windows, -6.0, seed=3000)
                else:
                    X_tr = _materialize_noisy(src_tr, "awgn", -6.0, 0, "train")
                    X_va = _materialize_noisy(src_va, "awgn", -6.0, 0, "val")
                    X_te = _materialize_noisy(sp.test_ds, "awgn", -6.0, 0, "test")
                r = train_eval_v23(
                    "bm3_frozen_all", X_tr, src_tr._labels, X_va, src_va._labels, X_te, sp.test_ds._labels,
                    sp.test_ds._bearing, sp.n_classes, seed=0, lr=lr_v, epochs=150, warmup_epochs=5, return_model=True,
                )
                model = r.pop("_model")
                X_clean = np.stack(sp.test_ds._windows, axis=0).astype(np.float32)
                X_awgn = _materialize_noisy(sp.test_ds, "awgn", -6.0, 0, "test")
                X_res = inject_resonant_impulse_param(sp.test_ds._windows, -6.0, seed=3000)
                probe_results[ds_name] = {
                    "trained_on": train_nt,
                    "test_f1": r["final_test_macro_f1"],
                    "activations": run_gating_probe(model, {"clean": X_clean, "awgn_-6dB": X_awgn, "resonant_-6dB": X_res}, dev),
                }
            probe_path.write_text(json.dumps(probe_results, indent=2), encoding="utf-8")
            print(f"[B3-PROBE] Wrote {probe_path}", flush=True)

    # ── B4: Wide-RF TCN-GLU (53.2 ms) + Resonant-Impulse Sensitivity Sweep ────
    if "B4" in args.blocks and "xjtu_fwd" in splits:
        sp = splits["xjtu_fwd"]
        # (a) tcn_glu_wide across awgn, pink_impulsive, resonant_impulsive (-6 dB)
        for ntype in ("awgn", "pink_impulsive", "resonant_impulsive"):
            for s in args.seeds:
                key = f"B4_WIDE_TCN|xjtu_fwd|{ntype}|-6.0|tcn_glu_wide|s{s}"
                if key in done:
                    continue
                src_tr, src_va = split_source_train_val(sp.train_ds, val_frac=0.15, seed=s)
                if ntype == "resonant_impulsive":
                    X_tr = inject_resonant_impulse_param(src_tr._windows, -6.0, seed=1000 + s)
                    X_va = inject_resonant_impulse_param(src_va._windows, -6.0, seed=2000 + s)
                    X_te = inject_resonant_impulse_param(sp.test_ds._windows, -6.0, seed=3000 + s)
                else:
                    X_tr = _materialize_noisy(src_tr, ntype, -6.0, s, "train")
                    X_va = _materialize_noisy(src_va, ntype, -6.0, s, "val")
                    X_te = _materialize_noisy(sp.test_ds, ntype, -6.0, s, "test")
                r = train_eval_v23(
                    "tcn_glu_wide", X_tr, src_tr._labels, X_va, src_va._labels, X_te, sp.test_ds._labels,
                    sp.test_ds._bearing, sp.n_classes, seed=s, lr=1e-4, epochs=150, warmup_epochs=5,
                )
                r.update({"cell_key": key, "block": "B4_WIDE_TCN", "dataset": "xjtu_fwd", "noise_type": ntype, "snr_db": -6.0})
                _append_row(jsonl_path, r); done.add(key)
                print(f"[B4-RF] xjtu_fwd | {ntype} | tcn_glu_wide | s{s} | F1={r['final_test_macro_f1']:.2f}", flush=True)

        # (b) Resonant-impulse parameter sensitivity sweep
        sens_regimes = {
            "res_fast_2k_0.5ms": dict(fc=2000.0, tau_ms=0.5, n_shocks=12, shock_power_frac=0.7),
            "res_heavy_6k_3.0ms": dict(fc=6000.0, tau_ms=3.0, n_shocks=4, shock_power_frac=0.3),
        }
        for rname, rkw in sens_regimes.items():
            for arm, lr_v in (("bm3_frozen_all", 3e-4), ("bm3_frozen_nogate", 3e-4), ("tcn_glu_wide", 1e-4)):
                for s in args.seeds:
                    key = f"B4_SENS|xjtu_fwd|{rname}|-6.0|{arm}|s{s}"
                    if key in done:
                        continue
                    src_tr, src_va = split_source_train_val(sp.train_ds, val_frac=0.15, seed=s)
                    X_tr = inject_resonant_impulse_param(src_tr._windows, -6.0, seed=4000 + s, **rkw)
                    X_va = inject_resonant_impulse_param(src_va._windows, -6.0, seed=5000 + s, **rkw)
                    X_te = inject_resonant_impulse_param(sp.test_ds._windows, -6.0, seed=6000 + s, **rkw)
                    r = train_eval_v23(
                        arm, X_tr, src_tr._labels, X_va, src_va._labels, X_te, sp.test_ds._labels,
                        sp.test_ds._bearing, sp.n_classes, seed=s, lr=lr_v, epochs=150, warmup_epochs=5,
                    )
                    r.update({"cell_key": key, "block": "B4_SENS", "dataset": "xjtu_fwd", "noise_type": rname, "snr_db": -6.0, "shock_params": rkw})
                    _append_row(jsonl_path, r); done.add(key)
                    print(f"[B4-SENS] {rname} | {arm} | s{s} | F1={r['final_test_macro_f1']:.2f}", flush=True)

    # ── B5: Paderborn Compound-Shift Factor Disentanglement ───────────────────
    if "B5" in args.blocks:
        for ds_name in ("pu_same_speed_art2real", "pu_same_bearing_speed"):
            if ds_name not in splits:
                continue
            sp = splits[ds_name]
            for s in args.seeds:
                # CSG-SSM3 at 0 dB AWGN
                key1 = f"B5_PU|{ds_name}|awgn|0.0|bm3_frozen_all|s{s}"
                if key1 not in done:
                    src_tr, src_va = split_source_train_val(sp.train_ds, val_frac=0.15, seed=s)
                    X_tr = _materialize_noisy(src_tr, "awgn", 0.0, s, "train")
                    X_va = _materialize_noisy(src_va, "awgn", 0.0, s, "val")
                    X_te = _materialize_noisy(sp.test_ds, "awgn", 0.0, s, "test")
                    r = train_eval_v23(
                        "bm3_frozen_all", X_tr, src_tr._labels, X_va, src_va._labels, X_te, sp.test_ds._labels,
                        sp.test_ds._bearing, sp.n_classes, seed=s, lr=3e-4, epochs=150, warmup_epochs=5,
                    )
                    r.update({"cell_key": key1, "block": "B5_PU_FACTORS", "dataset": ds_name, "noise_type": "awgn", "snr_db": 0.0})
                    _append_row(jsonl_path, r); done.add(key1)
                    print(f"[B5-PU] {ds_name} | CSG-SSM3 | s{s} | F1={r['final_test_macro_f1']:.2f}", flush=True)

                # Classical Hilbert SES-MLP at 0 dB AWGN
                key2 = f"B5_PU|{ds_name}|awgn|0.0|hilbert_ses_mlp|s{s}"
                if key2 not in done:
                    X_tr = _materialize_noisy(sp.train_ds, "awgn", 0.0, s, "train")
                    X_te = _materialize_noisy(sp.test_ds, "awgn", 0.0, s, "test")
                    r = train_eval_ses_mlp(X_tr, np.asarray(sp.train_ds._labels), X_te, np.asarray(sp.test_ds._labels), sp.n_classes, seed=s)
                    r.update({"cell_key": key2, "block": "B5_PU_FACTORS", "dataset": ds_name, "noise_type": "awgn", "snr_db": 0.0})
                    _append_row(jsonl_path, r); done.add(key2)
                    print(f"[B5-PU] {ds_name} | SES-MLP | s{s} | F1={r['final_test_macro_f1']:.2f}", flush=True)

    print(f"[v2.3] All requested blocks complete! Total rows in {jsonl_path}: {len(done)}")


if __name__ == "__main__":
    main()
