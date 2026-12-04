"""
Project 9.14: Equivalent Batch Scheduling, Corollary 1 Trajectories, and Causal N-MNIST Controls
==================================================================================================
Five-seed mechanistic control suite (SEEDS = [42, 7, 13, 99, 2024], ddof=0):
  Track O1: Real SHD 1x/batch EMA equivalence (`batch_end_eta555` and
            `batch_end_eq_ema` with beta_eq=0.85^11, anchor_eq=1-(1-3e-4)^11)
            plus empirical ||W_ff||_F and minimum smooth NMDA gate psi_min.
  Track O2: SCFD Epoch 0 -> Batch 5 -> Ep 1 -> Ep 2 -> Ep 4 -> Ep 12
            Corollary 1 signed-drift trajectory + ||W_ff||_F and psi_min.
  Track O3: Stratified 6k/2k N-MNIST strictly causal fixed-window [0, 315 ms]
            binning (zero per-sample t0 / t_max lookahead) across DFA,
            DDR (log1p and binary spikes), and WT-DFA (log1p and binary).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import tonic
import tonic.io
import torch
from torch.utils.data import DataLoader, TensorDataset

from ddr_lab import (
    DDRv4RecurrentSNN,
    extract_feedback_tensors,
    generate_cochlear_shd_digits,
    get_data_root,
    load_shd_split,
    paired_significance,
    svd_feedback_diagnostics,
)
from ddr_lab.neurons.lif import lif_step, smooth_nmda_gate

SEEDS = [42, 7, 13, 99, 2024]
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _summarize(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "values": [float(v) for v in values],
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _paired_summary(a: list[float], b: list[float]) -> dict[str, Any]:
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    t_stat, p_val = paired_significance(a, b)
    return {
        "mean_a": float(np.mean(a)),
        "std_a": float(np.std(a, ddof=0)),
        "mean_b": float(np.mean(b)),
        "std_b": float(np.std(b, ddof=0)),
        "mean_diff": float(diffs.mean()),
        "std_diff": float(diffs.std(ddof=0)),
        "t_stat": float(t_stat),
        "p_value": float(p_val),
    }


@torch.no_grad()
def _measure_min_nmda_gate(model: DDRv4RecurrentSNN, x_eval: torch.Tensor, steepness: float) -> list[float]:
    bsz, steps, _ = x_eval.shape
    v = [torch.zeros(bsz, h) for h in model.hidden_dims]
    z = [torch.zeros(bsz, h) for h in model.hidden_dims]
    thrs = model._get_buffer_list("thr")
    min_psi = [1.0] * model.depth
    for t in range(steps):
        inp = x_eval[:, t, :]
        for idx in range(model.depth):
            cur = inp @ model.w_ff[idx].t() + z[idx] @ model.w_rec[idx].t()
            v[idx], z[idx] = lif_step(v[idx], z[idx], cur, model.alpha, thrs[idx])
            psi = smooth_nmda_gate(v[idx], thrs[idx], gain=0.35, steepness=steepness)
            min_psi[idx] = min(min_psi[idx], float(psi.min().item()))
            inp = z[idx]
    return min_psi


@torch.no_grad()
def measure_cor1_signed_diagnostics(
    model: DDRv4RecurrentSNN,
    x_eval: torch.Tensor,
    *,
    gate_steepness: float = 1.0,
    cov_beta: float = 0.80,
) -> list[dict[str, float]]:
    bsz, steps, _ = x_eval.shape
    v = [torch.zeros(bsz, h) for h in model.hidden_dims]
    z = [torch.zeros(bsz, h) for h in model.hidden_dims]
    z_fast = [torch.zeros(bsz, h) for h in model.hidden_dims]
    sigma_mats = [torch.zeros(h, h) for h in model.hidden_dims]
    thrs = model._get_buffer_list("thr")

    for t in range(steps):
        inp = x_eval[:, t, :]
        for idx in range(model.depth):
            cur = inp @ model.w_ff[idx].t() + z[idx] @ model.w_rec[idx].t()
            v[idx], z[idx] = lif_step(v[idx], z[idx], cur, model.alpha, thrs[idx])
            psi = smooth_nmda_gate(v[idx], thrs[idx], gain=0.35, steepness=gate_steepness)
            dz = z[idx] - z_fast[idx]
            dz_c = dz - dz.mean(dim=0, keepdim=True)
            z_fast[idx] = cov_beta * z_fast[idx] + (1.0 - cov_beta) * z[idx]
            sigma_mats[idx] += ((dz_c * psi).t() @ dz_c) / float(bsz * steps)
            inp = z[idx]

    w_eff = model.w_out.detach()
    n_out = int(w_eff.shape[0])
    w_eff_list: list[torch.Tensor] = [w_eff] * model.depth
    for idx in range(model.depth - 1, -1, -1):
        w_eff_list[idx] = w_eff.clone()
        if idx > 0:
            w_eff = w_eff @ model.w_ff[idx].detach()

    Bs = model._get_buffer_list("B")
    out_layers: list[dict[str, float]] = []
    for idx in range(model.depth):
        mat = sigma_mats[idx]
        w_t = w_eff_list[idx].t()
        r_vec = w_t.norm(dim=1)
        b_hat = torch.nn.functional.normalize(Bs[idx].detach(), dim=1)
        w_hat = torch.nn.functional.normalize(w_t, dim=1)
        cos_th = (b_hat * w_hat).sum(dim=1).clamp(-1.0, 1.0)
        sin_sq = (1.0 - cos_th.pow(2)).clamp(min=0.0, max=1.0)
        sin_th = torch.sqrt(sin_sq)

        diag_sz = mat.diag().clamp(min=0.0)
        self_sig = diag_sz * r_vec
        self_drift = self_sig * sin_sq

        off_mat = mat - torch.diag(mat.diag())
        c_vec = off_mat @ w_t
        c_norm = c_vec.norm(dim=1)
        pi_w_hat = w_hat - cos_th.unsqueeze(1) * b_hat
        signed_cross = (c_vec * pi_w_hat).sum(dim=1)
        u_vec = pi_w_hat / sin_th.clamp(min=1e-6).unsqueeze(1)
        u_proj = (c_vec * u_vec).sum(dim=1)

        active = (self_sig > 1e-12) & (sin_th > 1e-4)
        n_act = int(active.sum().item())
        if n_act == 0:
            out_layers.append(
                {
                    "layer": idx + 1,
                    "n_out": n_out,
                    "n_active": 0,
                    "median_gamma_cs": float("nan"),
                    "frac_cs_positive": 0.0,
                    "frac_actual_net_positive": 0.0,
                    "rms_compression_ratio": 0.0,
                    "theoretical_inv_sqrt_k": 1.0 / math.sqrt(n_out),
                    "signed_mean_over_rms_c": 0.0,
                }
            )
            continue

        ratios = c_norm[active] / self_sig[active]
        cs_pos = sin_th[active] > ratios
        actual_drift = self_drift[active] + signed_cross[active]
        rms_c = float(torch.sqrt(c_norm[active].pow(2).mean()).item())
        rms_u = float(torch.sqrt(u_proj[active].pow(2).mean()).item())
        mean_u = float(u_proj[active].mean().item())
        out_layers.append(
            {
                "layer": idx + 1,
                "n_out": n_out,
                "n_active": n_act,
                "median_gamma_cs": float(ratios.median().item()),
                "frac_cs_positive": float(cs_pos.float().mean().item()),
                "frac_actual_net_positive": float((actual_drift > 0.0).float().mean().item()),
                "rms_compression_ratio": float(rms_u / max(rms_c, 1e-12)),
                "theoretical_inv_sqrt_k": float(1.0 / math.sqrt(n_out)),
                "signed_mean_over_rms_c": float(mean_u / max(rms_c, 1e-12)),
            }
        )
    return out_layers


def run_track_o1_shd_batch_equivalence(seeds: list[int]) -> dict[str, Any]:
    """Track O1: Test 1x/batch SHD EMA impulse equivalence (5.55x eta vs beta_eq=0.85^11)."""
    print("\n" + "=" * 78)
    print("TRACK O1: SHD 1x/BATCH EMA EQUIVALENCE & W_FF / PSI_MIN MONITORING")
    print("=" * 78)
    t0 = time.time()
    torch.set_num_threads(4)

    X_tr, y_tr = load_shd_split("train", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    X_te, y_te = load_shd_split("test", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)

    mult_555 = (1.0 - (0.85 ** 11)) / (1.0 - 0.85)
    beta_eq = 0.85 ** 11
    anchor_eq = 1.0 - ((1.0 - 3e-4) ** 11)

    r913_path = REPO_ROOT / "experiments" / "03_phase1_temporal_shd" / "project_9_13_audit_fixes" / "results_9_13_audit.json"
    r913 = json.loads(r913_path.read_text(encoding="utf-8"))
    ref_batch = [r["final_acc"] for r in r913["track_n1"]["n1a_eq2_vs_flush"]["runs"]["cov_only_batch_end"]]
    ref_step = [r["final_acc"] for r in r913["track_n1"]["n1a_eq2_vs_flush"]["runs"]["cov_only_step_flush"]]

    specs = [
        ("batch_end_eta555", dict(eta_B0=0.35 * mult_555, beta=0.85, anchor=3e-4)),
        ("batch_end_eq_ema", dict(eta_B0=0.35, beta=beta_eq, anchor=anchor_eq)),
    ]
    runs_by_mode: dict[str, list[dict[str, Any]]] = {n: [] for n, _ in specs}

    for mode_name, cfg in specs:
        for seed in seeds:
            _seed_everything(seed)
            t_run = time.time()
            model = DDRv4RecurrentSNN(
                n_in=140, hidden_dims=(128, 64), n_out=20, alpha=0.90,
                threshold_lr=0.002, feedback_radius=0.35, max_rec_norm=2.5,
                use_leaky_readout=True, rec_init_scale=0.35, seed=seed,
            )
            ref_bs = extract_feedback_tensors(model, mode="ddr")
            opt = torch.optim.Adam(model.parameters(), lr=0.009)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15, eta_min=1e-3)
            gen = torch.Generator().manual_seed(seed)
            loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=160, shuffle=True, generator=gen)

            acc_hist: list[float] = []
            wff_ep1: list[float] = []
            for ep in range(1, 16):
                eta_ep = cfg["eta_B0"] * (0.90 ** (ep - 1))
                for xb, yb in loader:
                    model.local_train_step(
                        xb, yb, opt, decision_start=20, eta_B=eta_ep,
                        beta=cfg["beta"], beta_ap=0.92, adapt_B=True, gate_mode="v4",
                        oja_decorrelate=True, oja_scale_mode="legacy",
                        anchor_decay=cfg["anchor"], epsi_decay=0.0,
                        use_readout_trace=True, depth_scale_lr=True, gate_steepness=1.2,
                        feedback_mode="ddr", cov_weight=1.0, cov_beta=0.80,
                        err_b_weight=0.0, cov_centering_mode="batch",
                        feedback_update_cadence="batch_end", cov_norm_mode="mean_row",
                        cov_step_flush=False,
                    )
                sched.step()
                acc_hist.append(float(model.evaluate(X_te, y_te, decision_start=20) * 100.0))
                if ep == 1:
                    wff_ep1 = [float(w.norm().item()) for w in model.w_ff]

            wff_ep15 = [float(w.norm().item()) for w in model.w_ff]
            psi_min_ep15 = _measure_min_nmda_gate(model, X_te, steepness=1.2)
            diag = svd_feedback_diagnostics(model, mode="ddr", ref_bs=ref_bs)
            runs_by_mode[mode_name].append({
                "seed": seed,
                "mode": mode_name,
                "peak_acc": float(max(acc_hist)),
                "final_acc": float(acc_hist[-1]),
                "acc_history": acc_hist,
                "cos_final": [float(c) for c in model.get_alignment_cosines()],
                "erank_final": [float(e) for e in diag["erank"]],
                "drift_rel_final": [float(d) for d in diag["drift_rel"]],
                "wff_norm_ep1": wff_ep1,
                "wff_norm_ep15": wff_ep15,
                "psi_min_ep15": psi_min_ep15,
                "runtime_sec": float(time.time() - t_run),
            })
            del model, opt, sched, loader
            gc.collect()
        fin = [r["final_acc"] for r in runs_by_mode[mode_name]]
        print(f"  [O1 SHD] {mode_name:<18} | fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}%", flush=True)

    stats = {}
    paired = {}
    for name, runs in runs_by_mode.items():
        fin = [r["final_acc"] for r in runs]
        pk = [r["peak_acc"] for r in runs]
        stats[name] = {
            "peak_acc": _summarize(pk),
            "final_acc": _summarize(fin),
            "cos_final_mean": [float(np.mean([r["cos_final"][i] for r in runs])) for i in range(2)],
            "erank_final_mean": [float(np.mean([r["erank_final"][i] for r in runs])) for i in range(2)],
            "wff_norm_ep1_mean": [float(np.mean([r["wff_norm_ep1"][i] for r in runs])) for i in range(2)],
            "wff_norm_ep15_mean": [float(np.mean([r["wff_norm_ep15"][i] for r in runs])) for i in range(2)],
            "psi_min_ep15_mean": [float(np.mean([r["psi_min_ep15"][i] for r in runs])) for i in range(2)],
            "mean_runtime_sec": float(np.mean([r["runtime_sec"] for r in runs])),
        }
        paired[f"{name}_vs_batch_end"] = _paired_summary(fin, ref_batch)
        paired[f"{name}_vs_step_flush"] = _paired_summary(fin, ref_step)

    return {
        "elapsed_seconds": float(time.time() - t0),
        "constants": {"mult_555": mult_555, "beta_eq": beta_eq, "anchor_eq": anchor_eq},
        "runs": runs_by_mode,
        "stats": stats,
        "paired": paired,
    }


def run_track_o2_scfd_cor1_trajectory(seeds: list[int]) -> dict[str, Any]:
    """Track O2: SCFD Epoch 0 -> Batch 5 -> Ep 1 -> Ep 2 -> Ep 4 -> Ep 12 Corollary 1 trajectory & ||W_ff||."""
    print("\n" + "=" * 78)
    print("TRACK O2: SCFD COROLLARY 1 TRAJECTORY & ||W_FF||_F / PSI_MIN")
    print("=" * 78)
    t0 = time.time()
    torch.set_num_threads(4)

    X_tr, y_tr = generate_cochlear_shd_digits(n_samples=1600, num_steps=25, n_channels=70, n_classes=20, seed=10, split="train")
    X_te, y_te = generate_cochlear_shd_digits(n_samples=400, num_steps=25, n_channels=70, n_classes=20, seed=20, split="test")

    checkpoints = ["ep0_init", "ep1_b5", "ep1", "ep2", "ep4", "ep12"]
    per_seed: list[dict[str, Any]] = []

    for seed in seeds:
        _seed_everything(seed)
        model = DDRv4RecurrentSNN(
            n_in=70, hidden_dims=(128, 64), n_out=20, alpha=0.90,
            threshold_lr=0.0, feedback_radius=0.12, max_rec_norm=2.5,
            use_leaky_readout=True, rec_init_scale=0.25, seed=seed,
        )
        opt = torch.optim.Adam(model.parameters(), lr=0.012)
        gen = torch.Generator().manual_seed(seed)
        loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True, generator=gen)

        snaps: dict[str, Any] = {}

        def _snap(tag: str) -> None:
            c1 = measure_cor1_signed_diagnostics(model, X_te, gate_steepness=1.1, cov_beta=0.80)
            cos = model.get_alignment_cosines()
            snaps[tag] = {
                "acc": float(model.evaluate(X_te, y_te, decision_start=18) * 100.0),
                "cos": [float(c) for c in cos],
                "cor1_l1_net_pos": float(c1[0]["frac_actual_net_positive"]),
                "cor1_l2_net_pos": float(c1[1]["frac_actual_net_positive"]),
                "cor1_l2_signed_mean": float(c1[1]["signed_mean_over_rms_c"]),
                "cor1_l2_cs_pos": float(c1[1]["frac_cs_positive"]),
                "wff_norms": [float(w.norm().item()) for w in model.w_ff],
                "wout_norm": float(model.w_out.norm().item()),
                "psi_min": _measure_min_nmda_gate(model, X_te, steepness=1.1),
            }

        _snap("ep0_init")
        for ep in range(1, 13):
            eta_ep = 0.15 * (0.85 ** (ep - 1))
            for b_i, (xb, yb) in enumerate(loader, start=1):
                model.local_train_step(
                    xb, yb, opt, decision_start=18, eta_B=eta_ep,
                    beta=0.85, beta_ap=0.92, adapt_B=True, gate_mode="v4",
                    oja_decorrelate=True, anchor_decay=3e-4, epsi_decay=0.0,
                    use_readout_trace=True, depth_scale_lr=True, gate_steepness=1.1,
                    feedback_mode="ddr", cov_weight=1.0, cov_beta=0.80,
                    err_b_weight=1.0, cov_centering_mode="batch",
                    feedback_update_cadence="per_step", cov_norm_mode="mean_row",
                )
                if ep == 1 and b_i == 5:
                    _snap("ep1_b5")
            if f"ep{ep}" in checkpoints:
                _snap(f"ep{ep}")

        per_seed.append({"seed": seed, "snaps": snaps})
        del model, opt, loader
        gc.collect()

    summary: dict[str, Any] = {}
    for cp in checkpoints:
        summary[cp] = {
            "acc_mean": float(np.mean([s["snaps"][cp]["acc"] for s in per_seed])),
            "cos_l1_mean": float(np.mean([s["snaps"][cp]["cos"][0] for s in per_seed])),
            "cos_l2_mean": float(np.mean([s["snaps"][cp]["cos"][1] for s in per_seed])),
            "l1_net_pos_mean": float(np.mean([s["snaps"][cp]["cor1_l1_net_pos"] for s in per_seed])),
            "l2_net_pos_mean": float(np.mean([s["snaps"][cp]["cor1_l2_net_pos"] for s in per_seed])),
            "l2_signed_mean": float(np.mean([s["snaps"][cp]["cor1_l2_signed_mean"] for s in per_seed])),
            "wff_l1_norm_mean": float(np.mean([s["snaps"][cp]["wff_norms"][0] for s in per_seed])),
            "wff_l2_norm_mean": float(np.mean([s["snaps"][cp]["wff_norms"][1] for s in per_seed])),
            "wout_norm_mean": float(np.mean([s["snaps"][cp]["wout_norm"] for s in per_seed])),
            "psi_min_l1_mean": float(np.mean([s["snaps"][cp]["psi_min"][0] for s in per_seed])),
            "psi_min_l2_mean": float(np.mean([s["snaps"][cp]["psi_min"][1] for s in per_seed])),
        }
        r = summary[cp]
        print(
            f"  [O2 SCFD] {cp:<8} | acc={r['acc_mean']:5.2f}% cos=[{r['cos_l1_mean']:+.3f},{r['cos_l2_mean']:+.3f}] "
            f"net>0=[{r['l1_net_pos_mean']*100:5.1f}%,{r['l2_net_pos_mean']*100:5.1f}%]",
            flush=True,
        )

    return {"elapsed_seconds": float(time.time() - t0), "summary": summary, "per_seed": per_seed}


def _load_causal_fixed_nmnist(
    split: str,
    *,
    num_steps: int = 20,
    spatial_pool: int = 2,
    fixed_span_us: float = 315000.0,
    max_samples: int = 6000,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    nmnist_root = get_data_root() / "nmnist" / "NMNIST"
    side = 34 // spatial_pool
    n_channels = 2 * side * side
    zip_name = tonic.datasets.NMNIST.train_filename if split == "train" else tonic.datasets.NMNIST.test_filename
    zip_path = nmnist_root / zip_name

    with zipfile.ZipFile(str(zip_path), "r") as zf:
        entries = sorted(n for n in zf.namelist() if n.endswith(".bin"))
        y_all = np.array([int(name.rsplit("/", 2)[-2]) for name in entries], dtype=np.int64)
        rng = np.random.default_rng(seed)
        per_cls = max(1, max_samples // 10)
        chosen = []
        for cls in range(10):
            cls_idx = np.flatnonzero(y_all == cls)
            chosen.append(rng.choice(cls_idx, size=min(per_cls, len(cls_idx)), replace=False))
        idx = np.sort(np.concatenate(chosen))[:max_samples]

        X_counts = np.zeros((len(idx), num_steps, n_channels), dtype=np.uint8)
        y_sub = y_all[idx]
        for out_i, src_i in enumerate(idx):
            with zf.open(entries[src_i], "r") as fp:
                ev = tonic.io.read_mnist_file(fp, tonic.datasets.NMNIST.dtype, is_stream=True)
            if ev.size == 0:
                continue
            t_ev = ev["t"].astype(np.float64)
            t_bins = np.clip((t_ev / fixed_span_us * (num_steps - 1)).astype(np.int64), 0, num_steps - 1)
            x_bins = np.clip(ev["x"].astype(np.int64) // spatial_pool, 0, side - 1)
            y_bins = np.clip(ev["y"].astype(np.int64) // spatial_pool, 0, side - 1)
            p_bins = np.clip(ev["p"].astype(np.int64), 0, 1)
            c_bins = (p_bins * side + y_bins) * side + x_bins
            sample = np.zeros((num_steps, n_channels), dtype=np.int32)
            np.add.at(sample, (t_bins, c_bins), 1)
            X_counts[out_i] = np.clip(sample, 0, 255).astype(np.uint8)

    return torch.from_numpy(X_counts), torch.from_numpy(y_sub).long()


def run_track_o3_nmnist_causal_fixed(seeds: list[int]) -> dict[str, Any]:
    """Track O3: Stratified 6k/2k N-MNIST strictly causal fixed-window [0, 315 ms] audit."""
    print("\n" + "=" * 78)
    print("TRACK O3: CAUSAL FIXED-315ms N-MNIST 6k/2k (LOG1P VS BINARY)")
    print("=" * 78)
    t0 = time.time()
    torch.set_num_threads(4)

    X_tr_cnt, y_tr = _load_causal_fixed_nmnist("train", max_samples=6000, seed=42)
    X_te_cnt, y_te = _load_causal_fixed_nmnist("test", max_samples=2000, seed=43)
    X_tr_log = torch.log1p(X_tr_cnt.float()) / float(np.log1p(8.0))
    X_te_log = torch.log1p(X_te_cnt.float()) / float(np.log1p(8.0))
    X_tr_bin = (X_tr_cnt > 0).float()
    X_te_bin = (X_te_cnt > 0).float()

    specs = [
        ("dfa_fixed315_log1p", X_tr_log, X_te_log, dict(adapt_B=False, feedback_mode="dfa", cov_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, eta_B0=0.0)),
        ("ddr_fixed315_log1p", X_tr_log, X_te_log, dict(adapt_B=True, feedback_mode="ddr", cov_weight=1.0, oja_decorrelate=True, anchor_decay=3e-4, eta_B0=0.22)),
        ("ddr_fixed315_binary", X_tr_bin, X_te_bin, dict(adapt_B=True, feedback_mode="ddr", cov_weight=1.0, oja_decorrelate=True, anchor_decay=3e-4, eta_B0=0.22)),
        ("wt_fixed315_log1p", X_tr_log, X_te_log, dict(adapt_B=False, feedback_mode="symmetric", cov_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, eta_B0=0.0)),
        ("wt_fixed315_binary", X_tr_bin, X_te_bin, dict(adapt_B=False, feedback_mode="symmetric", cov_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, eta_B0=0.0)),
    ]

    runs_out: dict[str, list[dict[str, Any]]] = {k: [] for k, *_ in specs}
    for mode, xtr, xte, kw in specs:
        diag_mode = "symmetric" if kw["feedback_mode"] == "symmetric" else ("dfa" if kw["feedback_mode"] == "dfa" else "ddr")
        for seed in seeds:
            _seed_everything(seed)
            t_run = time.time()
            model = DDRv4RecurrentSNN(
                n_in=578, hidden_dims=(128, 64), n_out=10, alpha=0.90,
                threshold_lr=0.001, feedback_radius=0.20, max_rec_norm=2.5,
                use_leaky_readout=True, rec_init_scale=0.30, seed=seed,
            )
            ref_bs = extract_feedback_tensors(model, mode=diag_mode)
            opt = torch.optim.Adam(model.parameters(), lr=0.009)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8, eta_min=1e-3)
            gen = torch.Generator().manual_seed(seed)
            loader = DataLoader(TensorDataset(xtr, y_tr), batch_size=384, shuffle=True, generator=gen)

            acc_hist: list[float] = []
            for ep in range(1, 9):
                eta_ep = kw["eta_B0"] * (0.88 ** (ep - 1)) if kw["adapt_B"] else 0.0
                for xb, yb in loader:
                    model.local_train_step(
                        xb, yb, opt, decision_start=14, eta_B=eta_ep,
                        beta=0.85, beta_ap=0.92, adapt_B=kw["adapt_B"], gate_mode="v4",
                        oja_decorrelate=kw["oja_decorrelate"], anchor_decay=kw["anchor_decay"],
                        epsi_decay=0.0, use_readout_trace=True, depth_scale_lr=True,
                        gate_steepness=1.1, feedback_mode=kw["feedback_mode"],
                        cov_weight=kw["cov_weight"], cov_beta=0.80, err_b_weight=1.0,
                        cov_centering_mode="batch", feedback_update_cadence="per_step",
                        cov_norm_mode="mean_row",
                    )
                sched.step()
                acc_hist.append(float(model.evaluate(xte, y_te, decision_start=14) * 100.0))

            if diag_mode == "symmetric":
                cos_fin = [1.0 for _ in range(model.depth)]
            else:
                cos_fin = [float(c) for c in model.get_alignment_cosines()]
            diag = svd_feedback_diagnostics(model, mode=diag_mode, ref_bs=ref_bs)
            runs_out[mode].append({
                "seed": seed,
                "mode": mode,
                "ep1_acc": float(acc_hist[0]),
                "peak_acc": float(max(acc_hist)),
                "final_acc": float(acc_hist[-1]),
                "acc_history": acc_hist,
                "cos_final": cos_fin,
                "erank_final": [float(e) for e in diag["erank"]],
                "runtime_sec": float(time.time() - t_run),
            })
            del model, opt, sched, loader
            gc.collect()
        fin = [r["final_acc"] for r in runs_out[mode]]
        print(f"  [O3 N-MNIST 315ms] {mode:<20} | fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}%", flush=True)

    stats = {}
    for mode, recs in runs_out.items():
        fin = [r["final_acc"] for r in recs]
        stats[mode] = {
            "ep1_acc": _summarize([r["ep1_acc"] for r in recs]),
            "peak_acc": _summarize([r["peak_acc"] for r in recs]),
            "final_acc": _summarize(fin),
            "cos_final_mean": [float(np.mean([r["cos_final"][i] for r in recs])) for i in range(2)],
            "erank_final_mean": [float(np.mean([r["erank_final"][i] for r in recs])) for i in range(2)],
            "mean_runtime_sec": float(np.mean([r["runtime_sec"] for r in recs])),
        }

    paired = {
        "ddr_log1p_vs_dfa": _paired_summary(
            [r["final_acc"] for r in runs_out["ddr_fixed315_log1p"]],
            [r["final_acc"] for r in runs_out["dfa_fixed315_log1p"]],
        ),
        "ddr_log1p_vs_wt": _paired_summary(
            [r["final_acc"] for r in runs_out["ddr_fixed315_log1p"]],
            [r["final_acc"] for r in runs_out["wt_fixed315_log1p"]],
        ),
        "ddr_bin_vs_wt_bin": _paired_summary(
            [r["final_acc"] for r in runs_out["ddr_fixed315_binary"]],
            [r["final_acc"] for r in runs_out["wt_fixed315_binary"]],
        ),
        "ddr_bin_vs_log1p": _paired_summary(
            [r["final_acc"] for r in runs_out["ddr_fixed315_binary"]],
            [r["final_acc"] for r in runs_out["ddr_fixed315_log1p"]],
        ),
    }
    return {"elapsed_seconds": float(time.time() - t0), "runs": runs_out, "stats": stats, "paired": paired}


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 9.14 Rebuttal & Audit Verification Suite")
    parser.add_argument("--track", choices=["all", "o1", "o2", "o3"], default="all")
    args = parser.parse_args()

    json_path = SCRIPT_DIR / "results_9_14_rebuttal.json"
    payload: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
    payload["seeds"] = SEEDS
    payload["ddof"] = 0

    if args.track in {"all", "o1"}:
        payload["track_o1_shd_batch_equiv"] = run_track_o1_shd_batch_equivalence(SEEDS)
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.track in {"all", "o2"}:
        payload["track_o2_scfd_cor1_traj"] = run_track_o2_scfd_cor1_trajectory(SEEDS)
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.track in {"all", "o3"}:
        payload["track_o3_nmnist_causal315"] = run_track_o3_nmnist_causal_fixed(SEEDS)
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload["total_elapsed_seconds"] = float(
        sum(
            payload[k]["elapsed_seconds"]
            for k in ("track_o1_shd_batch_equiv", "track_o2_scfd_cor1_traj", "track_o3_nmnist_causal315")
            if k in payload
        )
    )
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved Project 9.14 results: {json_path} ({payload['total_elapsed_seconds']:.1f}s)")


if __name__ == "__main__":
    main()
