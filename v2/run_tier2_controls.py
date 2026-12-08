"""Tier 2 Targeted Reviewer Controls for Paper 9 v2.1 (R1/R2/R3 Major Revision).

Four focused, self-contained, atomic-JSONL resumable control experiments:
  T2-C: Classical Hilbert Squared Envelope Spectrum (SES) + MLP/Linear baseline
        on xjtu_fwd, ottawa, pu_expanded (0 dB, -6 dB AWGN, -6 dB pink_impulsive).
  T2-A: BM3 Normalization Control (bm3_frozen_nogate_rmsnorm) on ottawa -6 dB
        AWGN & pink_impulsive to decouple RMSNorm from multiplicative gating (R3-M1).
  T2-B: Gated-S4D (GSS-style FFT/LTI + conv1d + SiLU gate) + non-BM3 NoGate
        (mamba2_frozen_nogate, tcn_nogate) under pink_impulsive -6 dB + efficiency
        benchmark for Gated-S4D (R3-M2, R1-M4).
  T2-D: Physical Damped-Sinusoid Resonant Impulses (tau=1.5 ms, fc=4 kHz) + pink
        background at -6 dB on xjtu_fwd (bm3, bm3_frozen_all, bm3_frozen_nogate,
        tcn_glu) to verify CSG-SSM3 beyond 1-sample Dirac spikes (R1-M3).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import hilbert
from sklearn.metrics import f1_score

from .benchmark_efficiency import _time_forward
from .datasets_v2 import (
    SimpleBearingDataset,
    load_ottawa_split,
    load_pu_split,
    load_xjtu_split,
    split_source_train_val,
)
from .models.ssm_family import PreNormSeqBackbone, build_v2_model, count_parameters
from .noise_regimes import V2NoisyDataset


def _materialize_noisy(base_ds: SimpleBearingDataset, noise_type: str, snr_db: float, seed: int, split: str) -> np.ndarray:
    """Materialize exact V2NoisyDataset stream as float32 (N, L) array."""
    nds = V2NoisyDataset(base_ds, noise_type=noise_type, snr_db=snr_db, rng_seed=seed, split=split)
    xs = []
    for i in range(len(nds)):
        item = nds[i]
        x = item[0]
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        xs.append(np.asarray(x, dtype=np.float32).ravel())
    return np.stack(xs, axis=0)


# ── Custom Tier-2 Control Architectures ──────────────────────────────────────

class GatedS4DLayer(nn.Module):
    """GSS-style Gated LTI SSM: pure-PyTorch FFT diagonal S4D kernel + causal conv1d + SiLU gate."""

    def __init__(self, d_model: int = 64, expand: int = 2, d_conv: int = 4, d_state: int = 16):
        super().__init__()
        self.d_inner = d_model * expand
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            groups=self.d_inner, padding=d_conv - 1, bias=True,
        )
        # Diagonal LTI complex eigenvalues (S4D-Lin initialization)
        self.log_dt = nn.Parameter(torch.empty(self.d_inner).uniform_(-4.0, -1.5))
        self.log_A_real = nn.Parameter(torch.full((self.d_inner, d_state), -0.5))
        self.A_imag = nn.Parameter(torch.pi * torch.arange(d_state, dtype=torch.float32).repeat(self.d_inner, 1))
        self.C_real = nn.Parameter(torch.randn(self.d_inner, d_state) * 0.1)
        self.C_imag = nn.Parameter(torch.randn(self.d_inner, d_state) * 0.1)
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def _kernel(self, L: int, device: torch.device) -> torch.Tensor:
        dt = torch.exp(self.log_dt).unsqueeze(-1)  # (H, 1)
        A = -torch.exp(self.log_A_real) + 1j * self.A_imag  # (H, N)
        C = torch.complex(self.C_real, self.C_imag)  # (H, N)
        dtA = dt * A
        # Vandermonde kernel over L steps
        t = torch.arange(L, device=device, dtype=torch.float32)
        # (H, N, L)
        K = torch.einsum("hn,hnl->hl", C * (torch.exp(dtA) - 1.0) / (A + 1e-6), torch.exp(dtA.unsqueeze(-1) * t))
        return K.real

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, L, _ = u.shape
        z, x = self.in_proj(u).chunk(2, dim=-1)
        x_c = F.silu(self.conv1d(x.transpose(1, 2))[..., :L])  # (B, H, L)
        K = self._kernel(L, u.device)  # (H, L)
        fft_len = 2 * L
        y = torch.fft.irfft(torch.fft.rfft(x_c, n=fft_len) * torch.fft.rfft(K, n=fft_len), n=fft_len)[..., :L]
        y = (y + x_c * self.D.view(1, -1, 1)).transpose(1, 2)  # (B, L, H)
        return self.out_proj(y * F.silu(z))


class RMSNormWrapper(nn.Module):
    """Applies RMSNorm directly after an inner sequence-mixing layer."""

    def __init__(self, inner: nn.Module, d_model: int = 64, eps: float = 1e-5):
        super().__init__()
        self.inner = inner
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, u: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        y = self.inner(u, *args, **kwargs)
        rms = torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y * rms * self.weight


def build_tier2_model(arm: str, n_classes: int, device: str = "cuda") -> nn.Module:
    if arm == "gated_s4d":
        layers = nn.ModuleList([GatedS4DLayer(d_model=64, expand=2, d_conv=4) for _ in range(4)])
        return PreNormSeqBackbone(layers, d_model=64, n_sensors=1, n_classes=n_classes).to(device)
    if arm == "bm3_frozen_nogate_rmsnorm":
        base = build_v2_model("bm3_frozen_nogate", n_classes=n_classes, device=device)
        if hasattr(base, "layers"):
            base.layers = nn.ModuleList([RMSNormWrapper(l, d_model=64).to(device) for l in base.layers])
        elif hasattr(base, "blocks"):
            base.blocks = nn.ModuleList([RMSNormWrapper(l, d_model=64).to(device) for l in base.blocks])
        return base
    return build_v2_model(arm, n_classes=n_classes, device=device)


# ── Physical Damped-Sinusoid Resonant Impulse Noise (T2-D) ───────────────────

def inject_resonant_impulse_batch(
    windows: list[np.ndarray],
    snr_db: float,
    seed: int,
    fs: float = 25600.0,
    fc: float = 4000.0,
    tau_ms: float = 1.5,
    n_shocks: int = 8,
) -> np.ndarray:
    """1/f pink background + physically damped sinusoidal structural ring-down impulses."""
    rng = np.random.default_rng(seed)
    X = np.stack([np.asarray(w, dtype=np.float32) for w in windows], axis=0)
    B, L = X.shape
    out = np.empty_like(X)
    t_ker = np.arange(int(round(5 * tau_ms * 1e-3 * fs)), dtype=np.float64) / fs
    ring = np.exp(-t_ker / (tau_ms * 1e-3)) * np.sin(2.0 * np.pi * fc * t_ker)
    ring /= np.sqrt(np.mean(ring ** 2) + 1e-12)
    freqs = np.fft.rfftfreq(L, d=1.0 / fs)
    pink_scale = 1.0 / np.maximum(freqs, 1.0) ** 0.5
    pink_scale[0] = 0.0

    for i in range(B):
        sig = X[i].astype(np.float64)
        # 1/f pink component
        white = rng.standard_normal(L)
        pink = np.fft.irfft(np.fft.rfft(white) * pink_scale, n=L)
        pink /= np.std(pink) + 1e-12
        # Damped resonant shock train
        shocks = np.zeros(L, dtype=np.float64)
        starts = rng.integers(0, max(1, L - len(ring)), size=n_shocks)
        amps = rng.choice([-1.0, 1.0], size=n_shocks) * rng.uniform(0.7, 1.3, size=n_shocks)
        for st, amp in zip(starts, amps):
            shocks[st : st + len(ring)] += amp * ring
        shocks /= np.std(shocks) + 1e-12
        # 50/50 power mixture of pink + resonant impulses, calibrated to exact SNR
        noise = pink + shocks
        sig_pow = float(np.mean(sig ** 2)) + 1e-12
        n_pow = float(np.mean(noise ** 2)) + 1e-12
        target_n_pow = sig_pow / (10.0 ** (snr_db / 10.0))
        y = sig + noise * np.sqrt(target_n_pow / n_pow)
        # Per-window standardization (matching v2 pipeline)
        y = (y - np.mean(y)) / (np.std(y) + 1e-8)
        out[i] = y.astype(np.float32)
    return out


# ── T2-C: Classical Hilbert Squared Envelope Spectrum Baseline ───────────────

def compute_ses_features(X: np.ndarray, n_bins: int = 256) -> np.ndarray:
    """Hilbert Squared Envelope Spectrum (log1p magnitude of first n_bins)."""
    env2 = np.abs(hilbert(X.astype(np.float64), axis=-1)) ** 2
    env2 = env2 - env2.mean(axis=-1, keepdims=True)
    spec = np.abs(np.fft.rfft(env2, axis=-1))[:, 1 : 1 + n_bins]
    feat = np.log1p(spec)
    return feat.astype(np.float32)


def run_t2c_envelope_baseline(out_path: Path, datasets: dict) -> None:
    done = _load_done_keys(out_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for ds_name, split in datasets.items():
        for noise_type, snr in [("awgn", 0.0), ("awgn", -6.0), ("pink_impulsive", -6.0)]:
            for seed in range(5):
                key = ("T2C_SES", ds_name, noise_type, snr, seed)
                if key in done:
                    continue
                torch.manual_seed(seed)
                np.random.seed(seed)
                X_tr = _materialize_noisy(split.train_ds, noise_type, snr, seed=seed, split="train")
                X_te = _materialize_noisy(split.test_ds, noise_type, snr, seed=seed, split="test")
                F_tr = compute_ses_features(X_tr)
                F_te = compute_ses_features(X_te)
                mu, sd = F_tr.mean(0, keepdims=True), F_tr.std(0, keepdims=True) + 1e-6
                F_tr, F_te = (F_tr - mu) / sd, (F_te - mu) / sd

                clf = nn.Sequential(
                    nn.Linear(F_tr.shape[1], 128), nn.GELU(), nn.Dropout(0.2),
                    nn.Linear(128, split.n_classes),
                ).to(device)
                opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-2)
                xt = torch.from_numpy(F_tr).to(device)
                yt = torch.tensor(split.train_ds._labels, dtype=torch.long, device=device)
                for _ in range(150):
                    opt.zero_grad()
                    loss = F.cross_entropy(clf(xt), yt)
                    loss.backward()
                    opt.step()
                clf.eval()
                with torch.no_grad():
                    preds = clf(torch.from_numpy(F_te).to(device)).argmax(dim=-1).cpu().numpy()
                f1 = 100.0 * f1_score(split.test_ds._labels, preds, average="macro")
                row = {
                    "block": "T2C_SES", "dataset": ds_name, "arm": "hilbert_ses_mlp",
                    "noise_type": noise_type, "snr_db": snr, "seed": seed,
                    "final_test_macro_f1": round(float(f1), 4),
                    "n_params": count_parameters(clf),
                }
                _append_jsonl(out_path, row)
                print(f"[T2-C] {ds_name} | {noise_type}({snr}dB) | s{seed} | SES-MLP F1={f1:.2f}")


# ── Generic Protocol-B Trainer for T2-A, T2-B, T2-D ──────────────────────────

def train_one_cell(
    arm: str,
    X_tr: np.ndarray, y_tr: list[int],
    X_te: np.ndarray, y_te: list[int],
    n_classes: int,
    seed: int,
    lr: float = 1e-3,
    epochs: int = 150,
    batch_size: int = 64,
) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()
    model = build_tier2_model(arm, n_classes=n_classes, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_tr_t = torch.from_numpy(X_tr[:, None, :])
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_tr_t, y_tr_t), batch_size=batch_size, shuffle=True
    )
    final_loss = 0.0
    for ep in range(epochs):
        model.train()
        if ep < 5:
            for g in opt.param_groups:
                g["lr"] = lr * float(ep + 1) / 5.0
        tot, n_b = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
            n_b += 1
        final_loss = tot / max(n_b, 1)
        if ep >= 5:
            sched.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_te), batch_size):
            xb = torch.from_numpy(X_te[i : i + batch_size, None, :]).to(device)
            preds.append(model(xb).argmax(dim=-1).cpu().numpy())
    y_pred = np.concatenate(preds)
    f1 = 100.0 * f1_score(y_te, y_pred, average="macro")
    return {
        "n_params": count_parameters(model),
        "lr": lr, "epochs": epochs,
        "final_train_loss": round(final_loss, 5),
        "final_test_macro_f1": round(float(f1), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _load_done_keys(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        keys.add((r["block"], r["dataset"], r["arm"], r["noise_type"], float(r["snr_db"]), int(r["seed"])))
    return keys


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()


def main() -> None:
    out_dir = Path(os.environ.get("P9_V2_OUT", "/content/drive/MyDrive/p9_v2_outputs"))
    out_jsonl = out_dir / "tier2_controls.jsonl"

    ds_xjtu = load_xjtu_split(os.environ["P9_XJTU_ROOT"], direction="fwd")
    ds_ottawa = load_ottawa_split(os.environ["P9_OTTAWA_ROOT"])
    ds_pu = load_pu_split(os.environ["P9_PU_ROOT"], cache_dir=str(out_dir / "pu_cache"))
    ds_map = {"xjtu_fwd": ds_xjtu, "ottawa_disjoint": ds_ottawa, "pu_expanded": ds_pu}

    # 1. T2-C: Classical Hilbert SES Baseline (~2 min)
    run_t2c_envelope_baseline(out_jsonl, ds_map)

    done = _load_done_keys(out_jsonl)

    # 2. T2-A: BM3 RMSNorm Control on Ottawa (-6 dB AWGN & Pink+Impulsive)
    for noise_type in ("awgn", "pink_impulsive"):
        for seed in range(5):
            key = ("T2A_RMSNORM", "ottawa_disjoint", "bm3_frozen_nogate_rmsnorm", noise_type, -6.0, seed)
            if key in done:
                continue
            X_tr = _materialize_noisy(ds_ottawa.train_ds, noise_type, -6.0, seed=seed, split="train")
            X_te = _materialize_noisy(ds_ottawa.test_ds, noise_type, -6.0, seed=seed, split="test")
            res = train_one_cell(
                "bm3_frozen_nogate_rmsnorm", X_tr, ds_ottawa.train_ds._labels,
                X_te, ds_ottawa.test_ds._labels, ds_ottawa.n_classes, seed=seed, lr=1e-3,
            )
            row = {"block": "T2A_RMSNORM", "dataset": "ottawa_disjoint", "arm": "bm3_frozen_nogate_rmsnorm",
                   "noise_type": noise_type, "snr_db": -6.0, "seed": seed, **res}
            _append_jsonl(out_jsonl, row)
            print(f"[T2-A] ottawa | {noise_type} | s{seed} | F1={res['final_test_macro_f1']:.2f}")

    # 3. T2-B: Gated-S4D & non-BM3 NoGate under Pink+Impulsive (-6 dB)
    t2b_jobs = [
        ("ottawa_disjoint", "gated_s4d", "awgn"),
        ("ottawa_disjoint", "gated_s4d", "pink_impulsive"),
        ("ottawa_disjoint", "mamba2_frozen_nogate", "pink_impulsive"),
        ("ottawa_disjoint", "tcn_nogate", "pink_impulsive"),
        ("xjtu_fwd", "gated_s4d", "awgn"),
        ("xjtu_fwd", "gated_s4d", "pink_impulsive"),
        ("xjtu_fwd", "mamba2_frozen_nogate", "pink_impulsive"),
        ("xjtu_fwd", "tcn_nogate", "pink_impulsive"),
    ]
    for ds_name, arm, noise_type in t2b_jobs:
        sp = ds_map[ds_name]
        for seed in range(5):
            key = ("T2B_GATED_S4D_NOGATE", ds_name, arm, noise_type, -6.0, seed)
            if key in done:
                continue
            X_tr = _materialize_noisy(sp.train_ds, noise_type, -6.0, seed=seed, split="train")
            X_te = _materialize_noisy(sp.test_ds, noise_type, -6.0, seed=seed, split="test")
            lr = 3e-4 if arm == "gated_s4d" else 1e-4
            res = train_one_cell(arm, X_tr, sp.train_ds._labels, X_te, sp.test_ds._labels, sp.n_classes, seed=seed, lr=lr)
            row = {"block": "T2B_GATED_S4D_NOGATE", "dataset": ds_name, "arm": arm,
                   "noise_type": noise_type, "snr_db": -6.0, "seed": seed, **res}
            _append_jsonl(out_jsonl, row)
            print(f"[T2-B] {ds_name} | {arm} | {noise_type} | s{seed} | F1={res['final_test_macro_f1']:.2f}")

    # 4. T2-D: Physical Resonant-Impulse Sensitivity on XJTU-SY (-6 dB)
    for arm in ("bm3", "bm3_frozen_all", "bm3_frozen_nogate", "tcn_glu"):
        for seed in range(5):
            key = ("T2D_RESONANT_IMP", "xjtu_fwd", arm, "resonant_impulsive", -6.0, seed)
            if key in done:
                continue
            X_tr = inject_resonant_impulse_batch(ds_xjtu.train_ds._windows, -6.0, seed=3000 + seed)
            X_te = inject_resonant_impulse_batch(ds_xjtu.test_ds._windows, -6.0, seed=4000 + seed)
            lr = 1e-4 if arm == "tcn_glu" else 3e-4
            res = train_one_cell(arm, X_tr, ds_xjtu.train_ds._labels, X_te, ds_xjtu.test_ds._labels, ds_xjtu.n_classes, seed=seed, lr=lr)
            row = {"block": "T2D_RESONANT_IMP", "dataset": "xjtu_fwd", "arm": arm,
                   "noise_type": "resonant_impulsive", "snr_db": -6.0, "seed": seed, **res}
            _append_jsonl(out_jsonl, row)
            print(f"[T2-D] xjtu_fwd | {arm} | resonant_imp | s{seed} | F1={res['final_test_macro_f1']:.2f}")

    # 5. Efficiency profile for gated_s4d (GPU + CPU)
    eff_path = out_dir / "tier2_gated_s4d_efficiency.json"
    if not eff_path.exists():
        m = build_tier2_model("gated_s4d", n_classes=2, device="cuda").eval()
        torch.cuda.reset_peak_memory_stats()
        x1 = torch.randn(1, 1, 2048, device="cuda")
        x64 = torch.randn(64, 1, 2048, device="cuda")
        row = {
            "arm": "gated_s4d",
            "n_params": count_parameters(m),
            "gpu_ms_per_win_b1": round(_time_forward(m, x1), 4),
            "gpu_ms_per_win_b64": round(_time_forward(m, x64), 4),
            "gpu_peak_mib_b64": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
        }
        m_cpu = m.to("cpu").eval()
        xc = torch.randn(1, 1, 2048, device="cpu")
        row["cpu_ms_per_win_b1"] = round(_time_forward(m_cpu, xc, warmup=3, iters=10), 4)
        eff_path.write_text(json.dumps(row, indent=2), encoding="utf-8")
        print("[T2-EFF] gated_s4d:", row)


if __name__ == "__main__":
    main()
