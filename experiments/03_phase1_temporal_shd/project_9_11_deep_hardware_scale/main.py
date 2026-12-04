"""
Project 9.11: Deep Multi-Class Scale, Cadence/Locality Isolation, Parity & Hardware Quantization
==================================================================================================
Evaluates mechanism scaling and hardware readiness on 5 paired seeds (N=5, ddof=0):
  Track I: (I1) Cadence isolation (`per_step` vs `batch_end` vs `cov_only`) on SCFD & Real SHD;
           (I2) Strictly neuron-local `per_row` covariance norm without Oja on Real SHD;
           (I3) Theorem 2 empirical ||c_j||_2 vs sigma_z^2 r_j diagnostics + XOR L=4,5 Oja ablation.
  Track J: (J1) 30-epoch DDR (rho_max in {2.5, 0.0}) parity vs BPTT 30ep on Real SHD;
           (J2) Trace-equipped DECOLLE restricted to decision window t >= 20 (`decolle_traces_dec20`).
  Track K: Deep multi-class scaling: SCFD L=4 (128-96-64-48), wider/deeper Real SHD L=3
           (256-128-64), and Temporal MNIST L=3 (6,400/2,000, 12 ep. CosineLR).
  Track L: Hardware readiness: PTQ (`INT8`/`INT6`) & online `INT8` QAT on SCFD & Real SHD, plus
           literal single-sample B=1 `tonic` streaming on Official Real SHD (8,156/2,264).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from ddr_lab import (
    DDRv4RecurrentSNN,
    encode_progressive_temporal_mnist,
    extract_feedback_tensors,
    generate_cochlear_shd_digits,
    generate_temporal_xor,
    get_mnist_loaders,
    load_shd_split,
    paired_significance,
    quantize_symmetric,
    svd_feedback_diagnostics,
)
from ddr_lab.neurons.lif import lif_step, smooth_nmda_gate

SEEDS = [42, 7, 13, 99, 2024]


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _paired_summary(a: list[float], b: list[float]) -> dict[str, float]:
    t_stat, p_val = paired_significance(a, b)
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return {
        "diff_mean": float(np.mean(diffs)),
        "diff_std": float(np.std(diffs, ddof=0)),
        "t_stat": float(t_stat),
        "p_value": float(p_val),
    }


def _summarize_runs(runs_by_mode: dict[str, list[dict[str, Any]]], modes: list[str]) -> dict[str, Any]:
    stats_out: dict[str, Any] = {}
    for m in modes:
        runs = runs_by_mode[m]
        item: dict[str, Any] = {
            "peak_mean": float(np.mean([r["peak_acc"] for r in runs])),
            "peak_std": float(np.std([r["peak_acc"] for r in runs], ddof=0)),
            "final_mean": float(np.mean([r["final_acc"] for r in runs])),
            "final_std": float(np.std([r["final_acc"] for r in runs], ddof=0)),
            "cos_final_mean": np.array([r["cos_history"][-1] for r in runs], dtype=np.float64).mean(axis=0).tolist(),
            "drift_rel_pct_final_mean": (
                np.array([r["b_drift_rel_history"][-1] for r in runs], dtype=np.float64).mean(axis=0) * 100.0
            ).tolist(),
            "erank_final_mean": np.array([r["b_erank_history"][-1] for r in runs], dtype=np.float64).mean(axis=0).tolist(),
        }
        if "ep1_acc" in runs[0]:
            item["ep1_mean"] = float(np.mean([r["ep1_acc"] for r in runs]))
            item["ep1_std"] = float(np.std([r["ep1_acc"] for r in runs], ddof=0))
        if "ep4_acc" in runs[0]:
            item["ep4_mean"] = float(np.mean([r["ep4_acc"] for r in runs]))
            item["ep4_std"] = float(np.std([r["ep4_acc"] for r in runs], ddof=0))
        if "ep12_acc" in runs[0]:
            item["ep12_mean"] = float(np.mean([r["ep12_acc"] for r in runs]))
        if "transition_epoch" in runs[0]:
            tr = [r["transition_epoch"] for r in runs if r["transition_epoch"] is not None]
            item["sustained_count"] = int(sum(1 for r in runs if r.get("sustained", False)))
            item["mean_transition_epoch"] = float(np.mean(tr)) if tr else None
            item["std_transition_epoch"] = float(np.std(tr, ddof=0)) if tr else None
        stats_out[m] = item
    return stats_out


@torch.no_grad()
def _measure_cosines(model: DDRv4RecurrentSNN, mode: str = "ddr") -> list[float]:
    if mode in {"sym_eprop", "symmetric"}:
        return [1.0 for _ in range(model.depth)]
    if mode in {"bptt", "decolle", "decolle_traces_dec20"}:
        return [0.0 for _ in range(model.depth)]
    return [float(x) for x in model.get_alignment_cosines()]


@torch.no_grad()
def _measure_thm5_cross_cov(
    model: DDRv4RecurrentSNN,
    x_eval: torch.Tensor,
    gate_steepness: float = 1.2,
    cov_beta: float = 0.80,
) -> list[dict[str, float]]:
    """Measure Theorem 2 self-signal sigma_z^2 * r_j, off-diagonal ||c_j||_2, and dead-zone ratio per layer."""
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
            z_fast[idx] = cov_beta * z_fast[idx] + (1.0 - cov_beta) * z[idx]
            sigma_mats[idx] += ((dz * psi).t() @ dz) / float(bsz * steps)
            inp = z[idx]

    w_eff = model.w_out.detach()
    w_eff_list: list[torch.Tensor] = [w_eff] * model.depth
    for idx in range(model.depth - 1, -1, -1):
        w_eff_list[idx] = w_eff.clone()
        if idx > 0:
            w_eff = w_eff @ model.w_ff[idx].detach()

    Bs = model._get_buffer_list("B")
    layer_stats: list[dict[str, float]] = []
    for idx in range(model.depth):
        mat = sigma_mats[idx]
        w_t = w_eff_list[idx].t()
        r_vec = w_t.norm(dim=1)
        b_hat = F.normalize(Bs[idx].detach(), dim=1)
        w_hat = F.normalize(w_t, dim=1)
        sin_th = torch.sqrt((1.0 - (b_hat * w_hat).sum(dim=1).pow(2)).clamp(min=0.0, max=1.0))

        diag_sz = mat.diag().clamp(min=0.0)
        self_sig = diag_sz * r_vec
        off_mat = mat - torch.diag(mat.diag())
        c_norm = (off_mat @ w_t).norm(dim=1)

        active = self_sig > 1e-12
        ratios = torch.zeros_like(self_sig)
        ratios[active] = c_norm[active] / self_sig[active]
        outside_deadzone = active & (sin_th > ratios)
        layer_stats.append(
            {
                "mean_self_sig": float(self_sig[active].mean().item()) if active.any() else 0.0,
                "mean_c_norm": float(c_norm[active].mean().item()) if active.any() else 0.0,
                "median_gamma_ratio": float(ratios[active].median().item()) if active.any() else float("nan"),
                "frac_outside_deadzone": float(outside_deadzone[active].float().mean().item()) if active.any() else 0.0,
            }
        )
    return layer_stats


def _train_sequence_dataset(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    *,
    n_in: int,
    hidden_dims: tuple[int, ...],
    n_out: int,
    alpha: float,
    threshold_lr: float,
    feedback_radius: float,
    max_rec_norm: float,
    rec_init_scale: float,
    use_leaky_readout: bool,
    decision_start: int,
    batch_size: int,
    epochs: int,
    lr: float,
    eta_B0: float,
    anneal: float,
    adapt_B: bool,
    feedback_mode: str,
    cov_weight: float,
    err_b_weight: float,
    oja_decorrelate: bool,
    anchor_decay: float,
    gate_steepness: float,
    use_readout_trace: bool,
    cov_centering_mode: str,
    feedback_update_cadence: str,
    cov_norm_mode: str,
    cosine_eta_min: float | None,
    quantize_bits: int | None,
    seeds: list[int],
    mode_name: str,
    measure_thm5: bool = False,
) -> list[dict[str, Any]]:
    diag_mode = "sym_eprop" if feedback_mode == "symmetric" else ("dfa" if feedback_mode == "dfa" else "ddr")
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        _seed_everything(seed)
        model = DDRv4RecurrentSNN(
            n_in=n_in,
            hidden_dims=hidden_dims,
            n_out=n_out,
            alpha=alpha,
            threshold_lr=threshold_lr,
            feedback_radius=feedback_radius,
            max_rec_norm=max_rec_norm,
            use_leaky_readout=use_leaky_readout,
            rec_init_scale=rec_init_scale,
            seed=seed,
        )
        if quantize_bits is not None:
            model.quantize_weights_and_feedback_(weight_bits=quantize_bits, feedback_bits=quantize_bits)
        ref_bs = extract_feedback_tensors(model, mode=diag_mode)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=cosine_eta_min)
            if cosine_eta_min is not None
            else None
        )
        gen = torch.Generator().manual_seed(seed)
        loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True, generator=gen)

        acc_hist: list[float] = []
        cos_hist: list[list[float]] = []
        drift_hist: list[list[float]] = []
        erank_hist: list[list[float]] = []
        first_95: int | None = None
        for ep in range(1, epochs + 1):
            eta_ep = eta_B0 * (anneal ** (ep - 1)) if adapt_B else 0.0
            for xb, yb in loader:
                model.local_train_step(
                    xb,
                    yb,
                    opt,
                    decision_start=decision_start,
                    eta_B=eta_ep,
                    beta=0.85,
                    beta_ap=0.92,
                    adapt_B=adapt_B,
                    gate_mode="v4",
                    oja_decorrelate=oja_decorrelate,
                    anchor_decay=anchor_decay,
                    epsi_decay=0.0,
                    use_readout_trace=use_readout_trace,
                    depth_scale_lr=True,
                    gate_steepness=gate_steepness,
                    feedback_mode=feedback_mode,
                    cov_weight=cov_weight,
                    cov_beta=0.80,
                    err_b_weight=err_b_weight,
                    cov_centering_mode=cov_centering_mode,
                    tonic_beta=0.96,
                    feedback_update_cadence=feedback_update_cadence,
                    cov_norm_mode=cov_norm_mode,
                )
                if quantize_bits is not None:
                    model.quantize_weights_and_feedback_(weight_bits=quantize_bits, feedback_bits=quantize_bits)
            if sched is not None:
                sched.step()
            acc = model.evaluate(X_te, y_te, decision_start=decision_start) * 100.0
            acc_hist.append(float(acc))
            if first_95 is None and acc >= 95.0:
                first_95 = ep
            cos_hist.append(_measure_cosines(model, feedback_mode))
            diag = svd_feedback_diagnostics(model, mode=diag_mode, ref_bs=ref_bs)
            drift_hist.append([float(v) for v in diag["drift_rel"]])
            erank_hist.append([float(v) for v in diag["erank"]])

        rec: dict[str, Any] = {
            "seed": seed,
            "mode": mode_name,
            "ep1_acc": float(acc_hist[0]),
            "peak_acc": float(max(acc_hist)),
            "final_acc": float(acc_hist[-1]),
            "acc_history": acc_hist,
            "cos_history": cos_hist,
            "b_drift_rel_history": drift_hist,
            "b_erank_history": erank_hist,
        }
        if epochs >= 4:
            rec["ep4_acc"] = float(acc_hist[3])
        if epochs >= 12:
            rec["ep12_acc"] = float(acc_hist[11])
        if n_out == 2:
            rec["transition_epoch"] = first_95
            rec["sustained"] = bool(first_95 is not None and acc_hist[-1] >= 90.0)
        if measure_thm5:
            rec["thm5_layers"] = _measure_thm5_cross_cov(model, X_te[: min(512, X_te.shape[0])], gate_steepness=gate_steepness)
        if quantize_bits is None and len(runs) == 0:
            # Also store PTQ evaluation on seed runs cleanly outside if handled separately
            pass
        rec["_ptq_state"] = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()}) if quantize_bits is None and epochs in {12, 15} else None
        runs.append(rec)
        del model, opt, sched, loader
        gc.collect()
    return runs


def run_track_i_mechanisms(seeds: list[int]) -> dict[str, Any]:
    """Track I: Cadence isolation (batch_end vs per_step vs cov_only), neuron-local per_row, and Thm 5 diagnostics."""
    print("\n" + "=" * 78)
    print("TRACK I: CADENCE ISOLATION, PER-ROW LOCALITY, & THEOREM 5 DIAGNOSTICS")
    print("=" * 78)
    torch.set_num_threads(4)
    t0 = time.time()

    # I1: SCFD cadence isolation
    X_tr, y_tr = generate_cochlear_shd_digits(n_samples=1600, num_steps=25, n_channels=70, n_classes=20, seed=10, split="train")
    X_te, y_te = generate_cochlear_shd_digits(n_samples=400, num_steps=25, n_channels=70, n_classes=20, seed=20, split="test")
    scfd_common = dict(
        n_in=70, hidden_dims=(128, 64), n_out=20, alpha=0.90, threshold_lr=0.0,
        feedback_radius=0.12, max_rec_norm=2.5, rec_init_scale=0.25, use_leaky_readout=True,
        decision_start=18, batch_size=64, epochs=12, lr=0.012, eta_B0=0.15, anneal=0.85,
        adapt_B=True, feedback_mode="ddr", cov_weight=1.0, oja_decorrelate=True, anchor_decay=3e-4,
        gate_steepness=1.1, use_readout_trace=True, cov_centering_mode="batch",
        cosine_eta_min=None, quantize_bits=None, seeds=seeds,
    )
    i1_scfd: dict[str, list[dict[str, Any]]] = {}
    for mname, err_w, cad in [("hybrid_per_step", 1.0, "per_step"), ("hybrid_batch_end", 1.0, "batch_end"), ("cov_only", 0.0, "per_step")]:
        runs = _train_sequence_dataset(X_tr, y_tr, X_te, y_te, err_b_weight=err_w, feedback_update_cadence=cad, cov_norm_mode="mean_row", mode_name=mname, measure_thm5=(mname == "hybrid_per_step"), **scfd_common)
        for r in runs:
            r.pop("_ptq_state", None)
        i1_scfd[mname] = runs
        print(f"  [I1 SCFD] {mname:<17} | fin={np.mean([r['final_acc'] for r in runs]):5.2f}%+/-{np.std([r['final_acc'] for r in runs], ddof=0):4.2f}%")

    i1_scfd_stats = _summarize_runs(i1_scfd, list(i1_scfd.keys()))
    i1_scfd_paired = {
        "batch_end_vs_cov_only": _paired_summary([r["final_acc"] for r in i1_scfd["hybrid_batch_end"]], [r["final_acc"] for r in i1_scfd["cov_only"]]),
        "batch_end_vs_per_step": _paired_summary([r["final_acc"] for r in i1_scfd["hybrid_batch_end"]], [r["final_acc"] for r in i1_scfd["hybrid_per_step"]]),
        "per_step_vs_cov_only": _paired_summary([r["final_acc"] for r in i1_scfd["hybrid_per_step"]], [r["final_acc"] for r in i1_scfd["cov_only"]]),
    }
    del X_tr, y_tr, X_te, y_te
    gc.collect()

    # I1b + I2: Real SHD cadence isolation & strictly neuron-local per_row (no Oja)
    X_s_tr, y_s_tr = load_shd_split("train", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    X_s_te, y_s_te = load_shd_split("test", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    shd_common = dict(
        n_in=140, hidden_dims=(128, 64), n_out=20, alpha=0.90, threshold_lr=0.002,
        feedback_radius=0.35, max_rec_norm=2.5, rec_init_scale=0.35, use_leaky_readout=True,
        decision_start=20, batch_size=160, epochs=15, lr=0.009, eta_B0=0.35, anneal=0.90,
        adapt_B=True, feedback_mode="ddr", cov_weight=1.0, anchor_decay=3e-4,
        gate_steepness=1.2, use_readout_trace=True, cov_centering_mode="batch",
        cosine_eta_min=1e-3, quantize_bits=None, seeds=seeds,
    )
    i2_shd: dict[str, list[dict[str, Any]]] = {}
    specs_shd = [
        ("hybrid_per_step", 1.0, "per_step", "mean_row", True, True),
        ("hybrid_batch_end", 1.0, "batch_end", "mean_row", True, False),
        ("cov_only", 0.0, "per_step", "mean_row", True, False),
        ("per_row_with_oja", 1.0, "per_step", "per_row", True, False),
        ("per_row_no_oja", 1.0, "per_step", "per_row", False, False),
    ]
    for mname, err_w, cad, cnorm, oja_f, thm5_f in specs_shd:
        runs = _train_sequence_dataset(X_s_tr, y_s_tr, X_s_te, y_s_te, err_b_weight=err_w, feedback_update_cadence=cad, cov_norm_mode=cnorm, oja_decorrelate=oja_f, mode_name=mname, measure_thm5=thm5_f, **shd_common)
        for r in runs:
            r.pop("_ptq_state", None)
        i2_shd[mname] = runs
        print(f"  [I2 SHD ] {mname:<17} | fin={np.mean([r['final_acc'] for r in runs]):5.2f}%+/-{np.std([r['final_acc'] for r in runs], ddof=0):4.2f}%")

    i2_shd_stats = _summarize_runs(i2_shd, [s[0] for s in specs_shd])
    i2_shd_paired = {
        "batch_end_vs_cov_only": _paired_summary([r["final_acc"] for r in i2_shd["hybrid_batch_end"]], [r["final_acc"] for r in i2_shd["cov_only"]]),
        "per_step_vs_batch_end": _paired_summary([r["final_acc"] for r in i2_shd["hybrid_per_step"]], [r["final_acc"] for r in i2_shd["hybrid_batch_end"]]),
        "per_row_no_oja_vs_full": _paired_summary([r["final_acc"] for r in i2_shd["per_row_no_oja"]], [r["final_acc"] for r in i2_shd["hybrid_per_step"]]),
        "per_row_oja_vs_full": _paired_summary([r["final_acc"] for r in i2_shd["per_row_with_oja"]], [r["final_acc"] for r in i2_shd["hybrid_per_step"]]),
    }
    del X_s_tr, y_s_tr, X_s_te, y_s_te
    gc.collect()

    # I3: XOR L=4,5 Oja ablation + Thm 5 diagnostics
    X_x_tr, y_x_tr = generate_temporal_xor(batch_size=640, num_steps=20, seed=100)
    X_x_te, y_x_te = generate_temporal_xor(batch_size=640, num_steps=20, seed=2026)
    i3_xor: dict[str, Any] = {}
    for depth, hdims in [("4", (20, 16, 12, 10)), ("5", (20, 18, 16, 14, 12))]:
        d_runs: dict[str, list[dict[str, Any]]] = {}
        for mname, eta_b, cov_w, oja_f, anc in [
            ("ddr_v4", 0.15, 0.0, False, 0.0),
            ("cov_with_oja", 0.15, 0.5, True, 3e-4),
            ("cov_no_oja", 0.15, 0.5, False, 3e-4),
        ]:
            runs = _train_sequence_dataset(
                X_x_tr, y_x_tr, X_x_te, y_x_te,
                n_in=5, hidden_dims=hdims, n_out=2, alpha=0.92, threshold_lr=0.005,
                feedback_radius=0.40, max_rec_norm=2.5, rec_init_scale=0.5, use_leaky_readout=False,
                decision_start=14, batch_size=64, epochs=40, lr=0.03, eta_B0=eta_b,
                anneal=(0.90 if cov_w > 0 else 1.0), adapt_B=True, feedback_mode="ddr",
                cov_weight=cov_w, err_b_weight=1.0, oja_decorrelate=oja_f, anchor_decay=anc,
                gate_steepness=1.2, use_readout_trace=False, cov_centering_mode="batch",
                feedback_update_cadence="per_step", cov_norm_mode="mean_row", cosine_eta_min=None,
                quantize_bits=None, seeds=seeds, mode_name=mname, measure_thm5=(mname != "ddr_v4"),
            )
            for r in runs:
                r.pop("_ptq_state", None)
            d_runs[mname] = runs
            cos_all = float(np.mean([np.mean(r["cos_history"][-1]) for r in runs]))
            ep95 = np.mean([r["transition_epoch"] for r in runs])
            print(f"  [I3 XOR L={depth}] {mname:<13} | ep95={ep95:4.1f} | cos={cos_all:+.3f}")
        i3_xor[depth] = {
            "runs": d_runs,
            "stats": _summarize_runs(d_runs, ["ddr_v4", "cov_with_oja", "cov_no_oja"]),
            "paired_cos_no_oja_vs_oja": _paired_summary(
                [float(np.mean(r["cos_history"][-1])) for r in d_runs["cov_no_oja"]],
                [float(np.mean(r["cos_history"][-1])) for r in d_runs["cov_with_oja"]],
            ),
            "paired_ep95_no_oja_vs_oja": _paired_summary(
                [float(r["transition_epoch"]) for r in d_runs["cov_no_oja"]],
                [float(r["transition_epoch"]) for r in d_runs["cov_with_oja"]],
            ),
        }
    del X_x_tr, y_x_tr, X_x_te, y_x_te
    gc.collect()
    return {
        "elapsed_seconds": float(time.time() - t0),
        "i1_scfd_cadence": {"runs": i1_scfd, "stats": i1_scfd_stats, "paired": i1_scfd_paired},
        "i2_shd_cadence_locality": {"runs": i2_shd, "stats": i2_shd_stats, "paired": i2_shd_paired},
        "i3_xor_oja_thm5": i3_xor,
    }


def _step_decolle_traces_dec20(
    model: DDRv4RecurrentSNN,
    opt: torch.optim.Optimizer,
    xb: torch.Tensor,
    yb: torch.Tensor,
    aux_heads: list[torch.Tensor],
    thrs: list[torch.Tensor],
) -> None:
    """Continuous-trace DECOLLE restricted to decision window t >= 20 for fair comparison."""
    bsz, steps, _ = xb.shape
    with torch.no_grad():
        v = [torch.zeros(bsz, h) for h in model.hidden_dims]
        z = [torch.zeros(bsz, h) for h in model.hidden_dims]
        v_aux = [torch.zeros(bsz, 20) for _ in model.hidden_dims]
        v_out = torch.zeros(bsz, 20)
        in_dims = [model.n_in, *model.hidden_dims[:-1]]
        e_ff = [torch.zeros(bsz, d) for d in in_dims]
        e_rec = [torch.zeros(bsz, h) for h in model.hidden_dims]
        e_out_tr = torch.zeros(bsz, model.hidden_dims[-1])
        g_ff = [torch.zeros_like(w) for w in model.w_ff]
        g_rec = [torch.zeros_like(w) for w in model.w_rec]
        g_out = torch.zeros_like(model.w_out)
        sc_tot = [torch.zeros(h) for h in model.hidden_dims]
        one_hot = torch.zeros(bsz, 20)
        one_hot.scatter_(1, yb.unsqueeze(1), 1.0)
        dec_len = max(1, steps - 20)
        for t in range(steps):
            inp = xb[:, t, :]
            for idx in range(model.depth):
                z_prev = z[idx]
                e_ff[idx] = model.alpha * e_ff[idx] + inp
                e_rec[idx] = model.alpha * e_rec[idx] + z_prev
                cur = inp @ model.w_ff[idx].t() + z_prev @ model.w_rec[idx].t()
                v_new = model.alpha * v[idx] * (1.0 - z_prev) + cur
                zn = (v_new >= thrs[idx]).float()
                sg = 1.0 / (1.0 + torch.abs(v_new - thrs[idx])).pow(2)
                v[idx] = v_new
                z[idx] = zn
                sc_tot[idx] += zn.mean(dim=0)
                v_aux[idx] = model.alpha * v_aux[idx] + zn @ aux_heads[idx].t()
                if t >= 20:
                    e_aux = (torch.softmax(v_aux[idx], dim=1) - one_hot) / float(dec_len)
                    local_sig = (e_aux @ aux_heads[idx]) * sg
                    g_ff[idx] += (local_sig.t() @ e_ff[idx]) / bsz
                    g_rec[idx] += (local_sig.t() @ e_rec[idx]) / bsz
                inp = zn
            e_out_tr = model.alpha * e_out_tr + z[-1]
            v_out = model.alpha * v_out + z[-1] @ model.w_out.t()
            if t >= 20:
                e_out = (torch.softmax(v_out, dim=1) - one_hot) / float(dec_len)
                g_out += (e_out.t() @ e_out_tr) / bsz
        opt.zero_grad()
        for idx in range(model.depth):
            model.w_ff[idx].grad = g_ff[idx]
            model.w_rec[idx].grad = g_rec[idx]
        model.w_out.grad = g_out
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        model.enforce_recurrent_bound()
        model.apply_threshold_homeostasis([s / steps for s in sc_tot])


def run_track_j_parity(seeds: list[int], ref_910: dict[str, Any] | None) -> dict[str, Any]:
    """Track J: 30-epoch covariant DDR (rho in {2.5, 0}) parity & decision-window decolle_traces_dec20."""
    print("\n" + "=" * 78)
    print("TRACK J: 30-EPOCH DDR v4-COV PARITY & WINDOW-MATCHED DECOLLE TRACES")
    print("=" * 78)
    torch.set_num_threads(4)
    t0 = time.time()
    X_tr, y_tr = load_shd_split("train", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    X_te, y_te = load_shd_split("test", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)

    runs_out: dict[str, list[dict[str, Any]]] = {}
    for mname, r_max in [("cov_30ep_rho25", 2.5), ("cov_30ep_norho", 0.0)]:
        runs = _train_sequence_dataset(
            X_tr, y_tr, X_te, y_te,
            n_in=140, hidden_dims=(128, 64), n_out=20, alpha=0.90, threshold_lr=0.002,
            feedback_radius=0.35, max_rec_norm=r_max, rec_init_scale=0.35, use_leaky_readout=True,
            decision_start=20, batch_size=160, epochs=30, lr=0.009, eta_B0=0.35, anneal=0.90,
            adapt_B=True, feedback_mode="ddr", cov_weight=1.0, err_b_weight=1.0,
            oja_decorrelate=True, anchor_decay=3e-4, gate_steepness=1.2, use_readout_trace=True,
            cov_centering_mode="batch", feedback_update_cadence="per_step", cov_norm_mode="mean_row",
            cosine_eta_min=5e-4, quantize_bits=None, seeds=seeds, mode_name=mname,
        )
        for r in runs:
            r.pop("_ptq_state", None)
        runs_out[mname] = runs
        print(f"  [J1] {mname:<18} | fin={np.mean([r['final_acc'] for r in runs]):5.2f}%+/-{np.std([r['final_acc'] for r in runs], ddof=0):4.2f}%")

    # J2: decolle_traces_dec20 (t >= 20 local CE with e_ff/e_rec accumulated over [0, 30))
    dec20_runs: list[dict[str, Any]] = []
    for seed in seeds:
        _seed_everything(seed)
        model = DDRv4RecurrentSNN(
            n_in=140, hidden_dims=(128, 64), n_out=20, alpha=0.90, threshold_lr=0.002,
            feedback_radius=0.35, max_rec_norm=2.5, use_leaky_readout=True, rec_init_scale=0.35, seed=seed,
        )
        ref_bs = extract_feedback_tensors(model, mode="dfa")
        opt = torch.optim.Adam(model.parameters(), lr=0.006)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15, eta_min=1e-3)
        gen = torch.Generator().manual_seed(seed)
        loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=160, shuffle=True, generator=gen)
        aux_heads = [torch.randn(20, h) / np.sqrt(h) for h in model.hidden_dims]
        thrs = model._get_buffer_list("thr")

        acc_hist: list[float] = []
        cos_hist: list[list[float]] = []
        drift_hist: list[list[float]] = []
        erank_hist: list[list[float]] = []
        for _ in range(1, 16):
            for xb, yb in loader:
                _step_decolle_traces_dec20(model, opt, xb, yb, aux_heads, thrs)
            sched.step()
            acc_hist.append(model.evaluate(X_te, y_te, decision_start=20) * 100.0)
            cos_hist.append(_measure_cosines(model, "decolle_traces_dec20"))
            diag = svd_feedback_diagnostics(model, mode="dfa", ref_bs=ref_bs)
            drift_hist.append([float(x) for x in diag["drift_rel"]])
            erank_hist.append([float(x) for x in diag["erank"]])

        dec20_runs.append(
            {
                "seed": seed,
                "mode": "decolle_traces_dec20",
                "ep15_acc": float(acc_hist[14]),
                "peak_acc": float(max(acc_hist)),
                "final_acc": float(acc_hist[-1]),
                "acc_history": acc_hist,
                "cos_history": cos_hist,
                "b_drift_rel_history": drift_hist,
                "b_erank_history": erank_hist,
            }
        )
        del model, opt, sched, loader
        gc.collect()
    runs_out["decolle_traces_dec20"] = dec20_runs
    print(f"  [J2] decolle_traces_dec20 | fin={np.mean([r['final_acc'] for r in dec20_runs]):5.2f}%+/-{np.std([r['final_acc'] for r in dec20_runs], ddof=0):4.2f}%")

    stats_j = _summarize_runs(runs_out, list(runs_out.keys()))
    paired_j: dict[str, Any] = {
        "cov30_norho_vs_rho25": _paired_summary([r["final_acc"] for r in runs_out["cov_30ep_norho"]], [r["final_acc"] for r in runs_out["cov_30ep_rho25"]]),
    }
    if ref_910 is not None and "track_h" in ref_910:
        bptt30 = [r["final_acc"] for r in ref_910["track_h"]["runs"]["bptt_30ep_norho"]]
        dectr_full = [r["final_acc"] for r in ref_910["track_h"]["runs"]["decolle_traces"]]
        paired_j["cov30_rho25_vs_bptt30"] = _paired_summary([r["final_acc"] for r in runs_out["cov_30ep_rho25"]], bptt30)
        paired_j["cov30_norho_vs_bptt30"] = _paired_summary([r["final_acc"] for r in runs_out["cov_30ep_norho"]], bptt30)
        paired_j["decolle_dec20_vs_full_traces"] = _paired_summary([r["final_acc"] for r in dec20_runs], dectr_full)
    del X_tr, y_tr, X_te, y_te
    gc.collect()
    return {"elapsed_seconds": float(time.time() - t0), "runs": runs_out, "stats": stats_j, "paired": paired_j}


def run_track_k_deep_scale(seeds: list[int]) -> dict[str, Any]:
    """Track K: Deep multi-class scaling: SCFD L=4, Real SHD L=3 (256-128-64), and Temporal MNIST Cosine-12."""
    print("\n" + "=" * 78)
    print("TRACK K: DEEP MULTI-CLASS SCALING (SCFD L=4, SHD L=3 256-128-64, MNIST COS-12)")
    print("=" * 78)
    torch.set_num_threads(4)
    t0 = time.time()

    # K1: Deep SCFD L=4 (128-96-64-48)
    X_c_tr, y_c_tr = generate_cochlear_shd_digits(n_samples=1600, num_steps=25, n_channels=70, n_classes=20, seed=10, split="train")
    X_c_te, y_c_te = generate_cochlear_shd_digits(n_samples=400, num_steps=25, n_channels=70, n_classes=20, seed=20, split="test")
    k1_runs: dict[str, list[dict[str, Any]]] = {}
    for mname, fb_m, adap, eta_b, cov_w, oja_f, anc in [
        ("dfa_fair", "dfa", False, 0.0, 0.0, False, 0.0),
        ("ddr_v4", "ddr", True, 0.15, 0.0, True, 3e-4),
        ("ddr_v4_cov", "ddr", True, 0.15, 1.0, True, 3e-4),
    ]:
        runs = _train_sequence_dataset(
            X_c_tr, y_c_tr, X_c_te, y_c_te,
            n_in=70, hidden_dims=(128, 96, 64, 48), n_out=20, alpha=0.90, threshold_lr=0.0,
            feedback_radius=0.12, max_rec_norm=2.5, rec_init_scale=0.25, use_leaky_readout=True,
            decision_start=18, batch_size=64, epochs=15, lr=0.012, eta_B0=eta_b, anneal=0.88,
            adapt_B=adap, feedback_mode=fb_m, cov_weight=cov_w, err_b_weight=1.0,
            oja_decorrelate=oja_f, anchor_decay=anc, gate_steepness=1.1, use_readout_trace=True,
            cov_centering_mode="batch", feedback_update_cadence="per_step", cov_norm_mode="mean_row",
            cosine_eta_min=None, quantize_bits=None, seeds=seeds, mode_name=mname,
        )
        for r in runs:
            r.pop("_ptq_state", None)
        k1_runs[mname] = runs
        print(f"  [K1 SCFD L=4] {mname:<11} | fin={np.mean([r['final_acc'] for r in runs]):5.2f}%+/-{np.std([r['final_acc'] for r in runs], ddof=0):4.2f}%")
    k1_out = {
        "runs": k1_runs,
        "stats": _summarize_runs(k1_runs, ["dfa_fair", "ddr_v4", "ddr_v4_cov"]),
        "paired": {
            "cov_vs_dfa": _paired_summary([r["final_acc"] for r in k1_runs["ddr_v4_cov"]], [r["final_acc"] for r in k1_runs["dfa_fair"]]),
            "cov_vs_v4": _paired_summary([r["final_acc"] for r in k1_runs["ddr_v4_cov"]], [r["final_acc"] for r in k1_runs["ddr_v4"]]),
        },
    }
    del X_c_tr, y_c_tr, X_c_te, y_c_te
    gc.collect()

    # K2: Deeper & Wider Real SHD L=3 (140 -> 256 -> 128 -> 64 -> 20, 20 epochs CosineLR)
    X_s_tr, y_s_tr = load_shd_split("train", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    X_s_te, y_s_te = load_shd_split("test", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    k2_runs: dict[str, list[dict[str, Any]]] = {}
    for mname, fb_m, adap, eta_b, cov_w, oja_f, anc in [
        ("dfa_fair", "dfa", False, 0.0, 0.0, False, 0.0),
        ("ddr_v4_cov", "ddr", True, 0.35, 1.0, True, 3e-4),
        ("sym_eprop", "symmetric", False, 0.0, 0.0, False, 0.0),
    ]:
        runs = _train_sequence_dataset(
            X_s_tr, y_s_tr, X_s_te, y_s_te,
            n_in=140, hidden_dims=(256, 128, 64), n_out=20, alpha=0.90, threshold_lr=0.002,
            feedback_radius=0.35, max_rec_norm=2.5, rec_init_scale=0.35, use_leaky_readout=True,
            decision_start=20, batch_size=160, epochs=20, lr=0.009, eta_B0=eta_b, anneal=0.92,
            adapt_B=adap, feedback_mode=fb_m, cov_weight=cov_w, err_b_weight=1.0,
            oja_decorrelate=oja_f, anchor_decay=anc, gate_steepness=1.2, use_readout_trace=True,
            cov_centering_mode="batch", feedback_update_cadence="per_step", cov_norm_mode="mean_row",
            cosine_eta_min=1e-3, quantize_bits=None, seeds=seeds, mode_name=mname,
        )
        for r in runs:
            r.pop("_ptq_state", None)
        k2_runs[mname] = runs
        print(f"  [K2 SHD L=3 ] {mname:<11} | fin={np.mean([r['final_acc'] for r in runs]):5.2f}%+/-{np.std([r['final_acc'] for r in runs], ddof=0):4.2f}%")
    k2_out = {
        "runs": k2_runs,
        "stats": _summarize_runs(k2_runs, ["dfa_fair", "ddr_v4_cov", "sym_eprop"]),
        "paired": {
            "cov_vs_dfa": _paired_summary([r["final_acc"] for r in k2_runs["ddr_v4_cov"]], [r["final_acc"] for r in k2_runs["dfa_fair"]]),
            "cov_vs_sym": _paired_summary([r["final_acc"] for r in k2_runs["ddr_v4_cov"]], [r["final_acc"] for r in k2_runs["sym_eprop"]]),
        },
    }
    del X_s_tr, y_s_tr, X_s_te, y_s_te
    gc.collect()
    k3_out = _run_k3_mnist_cos12(seeds)
    return {"elapsed_seconds": float(time.time() - t0), "k1_scfd_l4": k1_out, "k2_shd_l3_wide": k2_out, "k3_mnist_cos12": k3_out}


def _run_k3_mnist_cos12(seeds: list[int]) -> dict[str, Any]:
    """K3: Temporal MNIST L=3 (6,400/2,000, 12 ep. CosineLR 0.010 -> 1e-3)."""
    tr_raw, te_raw = get_mnist_loaders(train_samples=6400, test_samples=2000, batch_size=64, download=False)
    tr_pairs = [(x.clone(), y.clone()) for x, y in tr_raw]
    flat_imgs = torch.cat([x for x, _ in tr_pairs], dim=0)
    flat_tgts = torch.cat([y for _, y in tr_pairs], dim=0)
    test_gen = torch.Generator().manual_seed(2026)
    test_batches = [(encode_progressive_temporal_mnist(imgs, num_steps=16, generator=test_gen), tgts.clone()) for imgs, tgts in te_raw]

    k3_runs: dict[str, list[dict[str, Any]]] = {m: [] for m in ("dfa_fair", "ddr_v4_matched", "ddr_v4_cov")}
    for mname in ("dfa_fair", "ddr_v4_matched", "ddr_v4_cov"):
        diag_m = "dfa" if mname == "dfa_fair" else "ddr"
        for seed in seeds:
            _seed_everything(seed)
            model = DDRv4RecurrentSNN(
                n_in=196, hidden_dims=(128, 96, 64), n_out=10, alpha=0.90, threshold_lr=0.0,
                feedback_radius=0.12, max_rec_norm=2.5, use_leaky_readout=True, rec_init_scale=0.25, seed=seed,
            )
            ref_bs = extract_feedback_tensors(model, mode=diag_m)
            opt = torch.optim.Adam(model.parameters(), lr=0.010)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12, eta_min=1e-3)
            gen = torch.Generator().manual_seed(seed)
            loader = DataLoader(TensorDataset(flat_imgs, flat_tgts), batch_size=64, shuffle=True, generator=gen)

            acc_hist: list[float] = []
            cos_hist: list[list[float]] = []
            drift_hist: list[list[float]] = []
            erank_hist: list[list[float]] = []
            for ep in range(1, 13):
                eta_ep = 0.08 * (0.80 ** (ep - 1)) if mname != "dfa_fair" else 0.0
                for xb_img, yb in loader:
                    sp = encode_progressive_temporal_mnist(xb_img, num_steps=16)
                    model.local_train_step(
                        sp, yb, opt, decision_start=11, eta_B=eta_ep, beta=0.85, beta_ap=0.92,
                        adapt_B=(mname != "dfa_fair"), gate_mode="v4", oja_decorrelate=(mname != "dfa_fair"),
                        anchor_decay=3e-4 if mname != "dfa_fair" else 0.0, use_readout_trace=False,
                        depth_scale_lr=True, gate_steepness=1.2, feedback_mode=diag_m,
                        cov_weight=(1.0 if mname == "ddr_v4_cov" else 0.0), cov_beta=0.80,
                    )
                sched.step()
                c_tot, n_tot = 0.0, 0
                for sx, sy in test_batches:
                    bs = int(sy.shape[0])
                    c_tot += model.evaluate(sx, sy, decision_start=11) * bs
                    n_tot += bs
                acc_hist.append(float((c_tot / max(1, n_tot)) * 100.0))
                cos_hist.append(_measure_cosines(model, diag_m))
                diag = svd_feedback_diagnostics(model, mode=diag_m, ref_bs=ref_bs)
                drift_hist.append([float(v) for v in diag["drift_rel"]])
                erank_hist.append([float(v) for v in diag["erank"]])
            k3_runs[mname].append(
                {
                    "seed": seed,
                    "mode": mname,
                    "peak_acc": float(max(acc_hist)),
                    "final_acc": float(acc_hist[-1]),
                    "acc_history": acc_hist,
                    "cos_history": cos_hist,
                    "b_drift_rel_history": drift_hist,
                    "b_erank_history": erank_hist,
                }
            )
            del model, opt, sched, loader
            gc.collect()
        fin = [r["final_acc"] for r in k3_runs[mname]]
        print(f"  [K3 MNIST-12] {mname:<14} | fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}%")
    k3_out = {
        "runs": k3_runs,
        "stats": _summarize_runs(k3_runs, ["dfa_fair", "ddr_v4_matched", "ddr_v4_cov"]),
        "paired": {
            "cov_vs_dfa_fair": _paired_summary([r["final_acc"] for r in k3_runs["ddr_v4_cov"]], [r["final_acc"] for r in k3_runs["dfa_fair"]]),
            "cov_vs_v4_matched": _paired_summary([r["final_acc"] for r in k3_runs["ddr_v4_cov"]], [r["final_acc"] for r in k3_runs["ddr_v4_matched"]]),
        },
    }
    del tr_raw, te_raw, tr_pairs, flat_imgs, flat_tgts, test_batches
    gc.collect()
    return k3_out


def run_track_l_hardware(seeds: list[int]) -> dict[str, Any]:
    """Track L: PTQ (INT8/INT6) & Online INT8 QAT on SCFD & Real SHD + Literal B=1 streaming on Real SHD."""
    print("\n" + "=" * 78)
    print("TRACK L: HARDWARE QUANTIZATION (PTQ & ONLINE INT8 QAT) + B=1 REAL SHD")
    print("=" * 78)
    t0 = time.time()

    # L1a: SCFD PTQ (8/6-bit) & INT8 QAT
    torch.set_num_threads(4)
    X_c_tr, y_c_tr = generate_cochlear_shd_digits(n_samples=1600, num_steps=25, n_channels=70, n_classes=20, seed=10, split="train")
    X_c_te, y_c_te = generate_cochlear_shd_digits(n_samples=400, num_steps=25, n_channels=70, n_classes=20, seed=20, split="test")

    fp32_scfd = _train_sequence_dataset(
        X_c_tr, y_c_tr, X_c_te, y_c_te,
        n_in=70, hidden_dims=(128, 64), n_out=20, alpha=0.90, threshold_lr=0.0,
        feedback_radius=0.12, max_rec_norm=2.5, rec_init_scale=0.25, use_leaky_readout=True,
        decision_start=18, batch_size=64, epochs=12, lr=0.012, eta_B0=0.15, anneal=0.85,
        adapt_B=True, feedback_mode="ddr", cov_weight=1.0, err_b_weight=1.0,
        oja_decorrelate=True, anchor_decay=3e-4, gate_steepness=1.1, use_readout_trace=True,
        cov_centering_mode="batch", feedback_update_cadence="per_step", cov_norm_mode="mean_row",
        cosine_eta_min=None, quantize_bits=None, seeds=seeds, mode_name="fp32_cov",
    )
    ptq8_scfd, ptq6_scfd = [], []
    for r in fp32_scfd:
        st = r.pop("_ptq_state")
        for bits, dest in [(8, ptq8_scfd), (6, ptq6_scfd)]:
            m_q = DDRv4RecurrentSNN(70, (128, 64), 20, alpha=0.90, threshold_lr=0.0, feedback_radius=0.12, max_rec_norm=2.5, use_leaky_readout=True, rec_init_scale=0.25, seed=r["seed"])
            m_q.load_state_dict(st)
            m_q.quantize_weights_and_feedback_(weight_bits=bits, feedback_bits=bits)
            dest.append(float(m_q.evaluate(X_c_te, y_c_te, decision_start=18) * 100.0))

    qat8_cov_scfd = _train_sequence_dataset(
        X_c_tr, y_c_tr, X_c_te, y_c_te,
        n_in=70, hidden_dims=(128, 64), n_out=20, alpha=0.90, threshold_lr=0.0,
        feedback_radius=0.12, max_rec_norm=2.5, rec_init_scale=0.25, use_leaky_readout=True,
        decision_start=18, batch_size=64, epochs=12, lr=0.012, eta_B0=0.15, anneal=0.85,
        adapt_B=True, feedback_mode="ddr", cov_weight=1.0, err_b_weight=1.0,
        oja_decorrelate=True, anchor_decay=3e-4, gate_steepness=1.1, use_readout_trace=True,
        cov_centering_mode="batch", feedback_update_cadence="per_step", cov_norm_mode="mean_row",
        cosine_eta_min=None, quantize_bits=8, seeds=seeds, mode_name="qat_int8_cov",
    )
    for r in qat8_cov_scfd:
        r.pop("_ptq_state", None)
    del X_c_tr, y_c_tr, X_c_te, y_c_te
    gc.collect()

    # L1b: Real SHD PTQ (8/6-bit) & INT8 QAT (DFA Fair vs covariant DDR)
    X_s_tr, y_s_tr = load_shd_split("train", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    X_s_te, y_s_te = load_shd_split("test", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)

    fp32_shd = _train_sequence_dataset(
        X_s_tr, y_s_tr, X_s_te, y_s_te,
        n_in=140, hidden_dims=(128, 64), n_out=20, alpha=0.90, threshold_lr=0.002,
        feedback_radius=0.35, max_rec_norm=2.5, rec_init_scale=0.35, use_leaky_readout=True,
        decision_start=20, batch_size=160, epochs=15, lr=0.009, eta_B0=0.35, anneal=0.90,
        adapt_B=True, feedback_mode="ddr", cov_weight=1.0, err_b_weight=1.0,
        oja_decorrelate=True, anchor_decay=3e-4, gate_steepness=1.2, use_readout_trace=True,
        cov_centering_mode="batch", feedback_update_cadence="per_step", cov_norm_mode="mean_row",
        cosine_eta_min=1e-3, quantize_bits=None, seeds=seeds, mode_name="fp32_cov",
    )
    ptq8_shd, ptq6_shd = [], []
    for r in fp32_shd:
        st = r.pop("_ptq_state")
        for bits, dest in [(8, ptq8_shd), (6, ptq6_shd)]:
            m_q = DDRv4RecurrentSNN(140, (128, 64), 20, alpha=0.90, threshold_lr=0.002, feedback_radius=0.35, max_rec_norm=2.5, use_leaky_readout=True, rec_init_scale=0.35, seed=r["seed"])
            m_q.load_state_dict(st)
            m_q.quantize_weights_and_feedback_(weight_bits=bits, feedback_bits=bits)
            dest.append(float(m_q.evaluate(X_s_te, y_s_te, decision_start=20) * 100.0))

    qat8_dfa_shd = _train_sequence_dataset(
        X_s_tr, y_s_tr, X_s_te, y_s_te,
        n_in=140, hidden_dims=(128, 64), n_out=20, alpha=0.90, threshold_lr=0.002,
        feedback_radius=0.35, max_rec_norm=2.5, rec_init_scale=0.35, use_leaky_readout=True,
        decision_start=20, batch_size=160, epochs=15, lr=0.009, eta_B0=0.0, anneal=0.90,
        adapt_B=False, feedback_mode="dfa", cov_weight=0.0, err_b_weight=1.0,
        oja_decorrelate=False, anchor_decay=0.0, gate_steepness=1.2, use_readout_trace=True,
        cov_centering_mode="batch", feedback_update_cadence="per_step", cov_norm_mode="mean_row",
        cosine_eta_min=1e-3, quantize_bits=8, seeds=seeds, mode_name="qat_int8_dfa",
    )
    qat8_cov_shd = _train_sequence_dataset(
        X_s_tr, y_s_tr, X_s_te, y_s_te,
        n_in=140, hidden_dims=(128, 64), n_out=20, alpha=0.90, threshold_lr=0.002,
        feedback_radius=0.35, max_rec_norm=2.5, rec_init_scale=0.35, use_leaky_readout=True,
        decision_start=20, batch_size=160, epochs=15, lr=0.009, eta_B0=0.35, anneal=0.90,
        adapt_B=True, feedback_mode="ddr", cov_weight=1.0, err_b_weight=1.0,
        oja_decorrelate=True, anchor_decay=3e-4, gate_steepness=1.2, use_readout_trace=True,
        cov_centering_mode="batch", feedback_update_cadence="per_step", cov_norm_mode="mean_row",
        cosine_eta_min=1e-3, quantize_bits=8, seeds=seeds, mode_name="qat_int8_cov",
    )
    for r in qat8_dfa_shd + qat8_cov_shd:
        r.pop("_ptq_state", None)

    print(f"  [L1 SCFD] FP32={np.mean([r['final_acc'] for r in fp32_scfd]):.2f}% | PTQ8={np.mean(ptq8_scfd):.2f}% | PTQ6={np.mean(ptq6_scfd):.2f}% | QAT8={np.mean([r['final_acc'] for r in qat8_cov_scfd]):.2f}%")
    print(f"  [L1 SHD ] FP32={np.mean([r['final_acc'] for r in fp32_shd]):.2f}% | PTQ8={np.mean(ptq8_shd):.2f}% | PTQ6={np.mean(ptq6_shd):.2f}% | QAT8_Cov={np.mean([r['final_acc'] for r in qat8_cov_shd]):.2f}% vs QAT8_DFA={np.mean([r['final_acc'] for r in qat8_dfa_shd]):.2f}%")

    # L2: Literal B=1 streaming on Official Real SHD (batch_size=1, 2 full epochs = 16,312 single-sample updates/seed, threads=1)
    torch.set_num_threads(1)
    b1_dfa = _train_sequence_dataset(
        X_s_tr, y_s_tr, X_s_te, y_s_te,
        n_in=140, hidden_dims=(128, 64), n_out=20, alpha=0.90, threshold_lr=0.0005,
        feedback_radius=0.35, max_rec_norm=2.5, rec_init_scale=0.35, use_leaky_readout=True,
        decision_start=20, batch_size=1, epochs=2, lr=0.0015, eta_B0=0.0, anneal=0.80,
        adapt_B=False, feedback_mode="dfa", cov_weight=0.0, err_b_weight=1.0,
        oja_decorrelate=False, anchor_decay=0.0, gate_steepness=1.2, use_readout_trace=True,
        cov_centering_mode="batch", feedback_update_cadence="per_step", cov_norm_mode="mean_row",
        cosine_eta_min=3e-4, quantize_bits=None, seeds=seeds, mode_name="dfa_fair_b1_shd",
    )
    b1_cov = _train_sequence_dataset(
        X_s_tr, y_s_tr, X_s_te, y_s_te,
        n_in=140, hidden_dims=(128, 64), n_out=20, alpha=0.90, threshold_lr=0.0005,
        feedback_radius=0.35, max_rec_norm=2.5, rec_init_scale=0.35, use_leaky_readout=True,
        decision_start=20, batch_size=1, epochs=2, lr=0.0015, eta_B0=0.04, anneal=0.80,
        adapt_B=True, feedback_mode="ddr", cov_weight=1.0, err_b_weight=1.0,
        oja_decorrelate=True, anchor_decay=1e-4, gate_steepness=1.2, use_readout_trace=True,
        cov_centering_mode="tonic", feedback_update_cadence="per_step", cov_norm_mode="mean_row",
        cosine_eta_min=3e-4, quantize_bits=None, seeds=seeds, mode_name="cov_tonic_b1_shd",
    )
    for r in b1_dfa + b1_cov:
        r.pop("_ptq_state", None)
    print(f"  [L2 SHD B=1] DFA={np.mean([r['final_acc'] for r in b1_dfa]):.2f}%+/-{np.std([r['final_acc'] for r in b1_dfa], ddof=0):.2f}% | Cov(tonic)={np.mean([r['final_acc'] for r in b1_cov]):.2f}%+/-{np.std([r['final_acc'] for r in b1_cov], ddof=0):.2f}%")

    del X_s_tr, y_s_tr, X_s_te, y_s_te
    gc.collect()
    torch.set_num_threads(4)
    return {
        "elapsed_seconds": float(time.time() - t0),
        "l1_quantization": {
            "scfd": {
                "runs": {"fp32": fp32_scfd, "qat_int8_cov": qat8_cov_scfd},
                "ptq_int8_scores": ptq8_scfd,
                "ptq_int6_scores": ptq6_scfd,
                "ptq_int8_mean": float(np.mean(ptq8_scfd)),
                "ptq_int8_std": float(np.std(ptq8_scfd, ddof=0)),
                "ptq_int6_mean": float(np.mean(ptq6_scfd)),
                "ptq_int6_std": float(np.std(ptq6_scfd, ddof=0)),
                "stats": _summarize_runs({"fp32": fp32_scfd, "qat_int8_cov": qat8_cov_scfd}, ["fp32", "qat_int8_cov"]),
                "paired_qat8_vs_fp32": _paired_summary([r["final_acc"] for r in qat8_cov_scfd], [r["final_acc"] for r in fp32_scfd]),
            },
            "shd": {
                "runs": {"fp32": fp32_shd, "qat_int8_dfa": qat8_dfa_shd, "qat_int8_cov": qat8_cov_shd},
                "ptq_int8_scores": ptq8_shd,
                "ptq_int6_scores": ptq6_shd,
                "ptq_int8_mean": float(np.mean(ptq8_shd)),
                "ptq_int8_std": float(np.std(ptq8_shd, ddof=0)),
                "ptq_int6_mean": float(np.mean(ptq6_shd)),
                "ptq_int6_std": float(np.std(ptq6_shd, ddof=0)),
                "stats": _summarize_runs({"fp32": fp32_shd, "qat_int8_dfa": qat8_dfa_shd, "qat_int8_cov": qat8_cov_shd}, ["fp32", "qat_int8_dfa", "qat_int8_cov"]),
                "paired_qat8_cov_vs_fp32": _paired_summary([r["final_acc"] for r in qat8_cov_shd], [r["final_acc"] for r in fp32_shd]),
                "paired_qat8_cov_vs_dfa": _paired_summary([r["final_acc"] for r in qat8_cov_shd], [r["final_acc"] for r in qat8_dfa_shd]),
            },
        },
        "l2_shd_b1_stream": {
            "config": {"batch_size": 1, "epochs": 2, "updates_per_seed": 16312, "lr": "0.0015->3e-4", "eta_B0": 0.04, "threads": 1},
            "runs": {"dfa_fair_b1": b1_dfa, "cov_tonic_b1": b1_cov},
            "stats": _summarize_runs({"dfa_fair_b1": b1_dfa, "cov_tonic_b1": b1_cov}, ["dfa_fair_b1", "cov_tonic_b1"]),
            "paired_ep1": _paired_summary([r["ep1_acc"] for r in b1_cov], [r["ep1_acc"] for r in b1_dfa]),
            "paired_final": _paired_summary([r["final_acc"] for r in b1_cov], [r["final_acc"] for r in b1_dfa]),
        },
    }


def render_plot(out_dir: Path, payload: dict[str, Any], ref_910: dict[str, Any] | None) -> None:
    """Render 4-panel Project 9.11 figure and sync cleanly to paper figures directory."""
    if not all(k in payload for k in ("track_i", "track_j", "track_k", "track_l")):
        print("[SKIP] render_plot waiting until track_i, track_j, track_k, track_l are populated.")
        return

    paper_fig_dir = out_dir.parents[2] / "papers" / "paper1_ddr_neurips2026" / "figures"
    rc = {
        "font.size": 10.0,
        "axes.titlesize": 10.6,
        "axes.labelsize": 9.6,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 7.8,
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))

        # Panel A: Cadence & Per-Row Locality (Track I1 & I2 on Real SHD)
        ax = axes[0, 0]
        i2s = payload["track_i"]["i2_shd_cadence_locality"]["stats"]
        labels_a = ["Hybrid\nPer-Step", "Hybrid\nBatch-End", "Cov-Only\n(1x)", "Per-Row\n(w/ Oja)", "Per-Row\n(No Oja)"]
        keys_a = ["hybrid_per_step", "hybrid_batch_end", "cov_only", "per_row_with_oja", "per_row_no_oja"]
        vals_a = [i2s[k]["final_mean"] for k in keys_a]
        errs_a = [i2s[k]["final_std"] for k in keys_a]
        cols_a = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"]
        bars = ax.bar(np.arange(len(labels_a)), vals_a, yerr=errs_a, capsize=3.5, color=cols_a, alpha=0.88)
        for b, v, e in zip(bars, vals_a, errs_a):
            ax.text(b.get_x() + b.get_width() / 2.0, v + e + 0.8, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax.set_xticks(np.arange(len(labels_a)))
        ax.set_xticklabels(labels_a, fontsize=8.0)
        ax.set_ylim(50, 72)
        ax.set_ylabel("Official Real SHD Final Acc. (%)")
        ax.set_title("A. SHD Cadence Isolation & Neuron-Local Per-Row Norm", fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

        # Panel B: 30-Epoch Parity & Window-Matched DECOLLE Traces (Track J)
        ax = axes[0, 1]
        js = payload["track_j"]["stats"]
        bptt30_m = ref_910["track_h"]["stats"]["bptt_30ep_norho"]["final_mean"] if ref_910 else 77.12
        bptt30_s = ref_910["track_h"]["stats"]["bptt_30ep_norho"]["final_std"] if ref_910 else 1.80
        dec_full_m = ref_910["track_h"]["stats"]["decolle_traces"]["final_mean"] if ref_910 else 68.64
        dec_full_s = ref_910["track_h"]["stats"]["decolle_traces"]["final_std"] if ref_910 else 1.79
        labels_b = ["DECOLLE\nTraces\n(t>=20)", "DECOLLE\nTraces\n(t=0..29)", "DDR v4-Cov\n30ep\n(rho=2.5)", "DDR v4-Cov\n30ep\n(rho=0)", "BPTT\n30ep\n(rho=0)"]
        vals_b = [js["decolle_traces_dec20"]["final_mean"], dec_full_m, js["cov_30ep_rho25"]["final_mean"], js["cov_30ep_norho"]["final_mean"], bptt30_m]
        errs_b = [js["decolle_traces_dec20"]["final_std"], dec_full_s, js["cov_30ep_rho25"]["final_std"], js["cov_30ep_norho"]["final_std"], bptt30_s]
        cols_b = ["#8c564b", "#bcbd22", "#ff7f0e", "#17becf", "#7f0000"]
        bars = ax.bar(np.arange(len(labels_b)), vals_b, yerr=errs_b, capsize=3.5, color=cols_b, alpha=0.88)
        for b, v, e in zip(bars, vals_b, errs_b):
            ax.text(b.get_x() + b.get_width() / 2.0, v + e + 1.0, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax.set_xticks(np.arange(len(labels_b)))
        ax.set_xticklabels(labels_b, fontsize=7.8)
        ax.set_ylim(30, 88)
        ax.set_ylabel("Official Real SHD Final Acc. (%)")
        ax.set_title("B. 30-Ep Parity & Decision-Window DECOLLE (Track J)", fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

        # Panel C: Deep Multi-Class L=3,4 Scaling (Track K)
        ax = axes[1, 0]
        tk = payload["track_k"]
        x_c = np.arange(3)
        w_c = 0.25
        dfa_c = [tk["k1_scfd_l4"]["stats"]["dfa_fair"]["final_mean"], tk["k2_shd_l3_wide"]["stats"]["dfa_fair"]["final_mean"], tk["k3_mnist_cos12"]["stats"]["dfa_fair"]["final_mean"]]
        dfa_ce = [tk["k1_scfd_l4"]["stats"]["dfa_fair"]["final_std"], tk["k2_shd_l3_wide"]["stats"]["dfa_fair"]["final_std"], tk["k3_mnist_cos12"]["stats"]["dfa_fair"]["final_std"]]
        v4_c = [tk["k1_scfd_l4"]["stats"]["ddr_v4"]["final_mean"], tk["k2_shd_l3_wide"]["stats"]["sym_eprop"]["final_mean"], tk["k3_mnist_cos12"]["stats"]["ddr_v4_matched"]["final_mean"]]
        v4_ce = [tk["k1_scfd_l4"]["stats"]["ddr_v4"]["final_std"], tk["k2_shd_l3_wide"]["stats"]["sym_eprop"]["final_std"], tk["k3_mnist_cos12"]["stats"]["ddr_v4_matched"]["final_std"]]
        cov_c = [tk["k1_scfd_l4"]["stats"]["ddr_v4_cov"]["final_mean"], tk["k2_shd_l3_wide"]["stats"]["ddr_v4_cov"]["final_mean"], tk["k3_mnist_cos12"]["stats"]["ddr_v4_cov"]["final_mean"]]
        cov_ce = [tk["k1_scfd_l4"]["stats"]["ddr_v4_cov"]["final_std"], tk["k2_shd_l3_wide"]["stats"]["ddr_v4_cov"]["final_std"], tk["k3_mnist_cos12"]["stats"]["ddr_v4_cov"]["final_std"]]
        b1 = ax.bar(x_c - w_c, dfa_c, w_c, yerr=dfa_ce, capsize=3, label="DFA Fair", color="#2ca02c", alpha=0.88)
        b2 = ax.bar(x_c, v4_c, w_c, yerr=v4_ce, capsize=3, label="Ref (v4 / Sym WT)", color="#1f77b4", alpha=0.88)
        b3 = ax.bar(x_c + w_c, cov_c, w_c, yerr=cov_ce, capsize=3, label="DDR v4-Cov", color="#ff7f0e", alpha=0.92)
        for bars, errs in [(b1, dfa_ce), (b2, v4_ce), (b3, cov_ce)]:
            for b, e in zip(bars, errs):
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2.0, h + e + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        ax.set_xticks(x_c)
        ax.set_xticklabels(["SCFD L=4\n(128-96-64-48)", "SHD L=3\n(256-128-64)", "MNIST L=3\n(6.4k, 12ep Cos)"], fontsize=8.0)
        ax.set_ylim(25, 112)
        ax.set_ylabel("Final Test Acc. (%)")
        ax.set_title("C. Deep L=3,4 Multi-Class & MNIST-Cos12 Scaling (Track K)", fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper center", ncol=3, fontsize=7.5, framealpha=0.92)

        # Panel D: Hardware INT8 Quantization & B=1 SHD Streaming (Track L)
        ax = axes[1, 1]
        tl1 = payload["track_l"]["l1_quantization"]
        tl2 = payload["track_l"]["l2_shd_b1_stream"]["stats"]
        labels_d = [
            "SHD\nFP32 Cov",
            "SHD\nPTQ-8",
            "SHD\nPTQ-6",
            "SHD QAT\nINT8 DFA",
            "SHD QAT\nINT8 Cov",
            "SHD B=1\nDFA (2ep)",
            "SHD B=1\nCov (2ep)",
        ]
        vals_d = [
            tl1["shd"]["stats"]["fp32"]["final_mean"],
            tl1["shd"]["ptq_int8_mean"],
            tl1["shd"]["ptq_int6_mean"],
            tl1["shd"]["stats"]["qat_int8_dfa"]["final_mean"],
            tl1["shd"]["stats"]["qat_int8_cov"]["final_mean"],
            tl2["dfa_fair_b1"]["final_mean"],
            tl2["cov_tonic_b1"]["final_mean"],
        ]
        errs_d = [
            tl1["shd"]["stats"]["fp32"]["final_std"],
            tl1["shd"]["ptq_int8_std"],
            tl1["shd"]["ptq_int6_std"],
            tl1["shd"]["stats"]["qat_int8_dfa"]["final_std"],
            tl1["shd"]["stats"]["qat_int8_cov"]["final_std"],
            tl2["dfa_fair_b1"]["final_std"],
            tl2["cov_tonic_b1"]["final_std"],
        ]
        cols_d = ["#1f77b4", "#17becf", "#9467bd", "#2ca02c", "#ff7f0e", "#7f7f7f", "#d62728"]
        bars = ax.bar(np.arange(len(labels_d)), vals_d, yerr=errs_d, capsize=3.0, color=cols_d, alpha=0.88)
        for b, v, e in zip(bars, vals_d, errs_d):
            ax.text(b.get_x() + b.get_width() / 2.0, v + e + 1.3, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        ax.axvline(4.5, color="#555555", ls="--", lw=1.0, alpha=0.6)
        ax.set_xticks(np.arange(len(labels_d)))
        ax.set_xticklabels(labels_d, fontsize=7.3)
        ax.set_ylim(0, 76)
        ax.set_ylabel("Official Real SHD Test Acc. (%)")
        ax.set_title("D. Real SHD Hardware Quantization & B=1 Streaming (Track L)", fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

        plt.suptitle("Project 9.11: Cadence/Locality, Deep L=3-4 Scaling, Quantization, & B=1 SHD (N=5)", fontsize=12.2, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        local_png = out_dir / "deep_hardware_scale.png"
        paper_png = paper_fig_dir / "deep_hardware_scale.png"
        plt.savefig(local_png, dpi=240, bbox_inches="tight")
        if paper_fig_dir.exists():
            plt.savefig(paper_png, dpi=240, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved figure: {local_png} and synced to {paper_png}")


def _merge_and_save(out_dir: Path, json_path: Path, ref_910: dict[str, Any] | None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Safely merge on-disk JSON and per-track checkpoints before writing results_9_11_scale.json."""
    merged: dict[str, Any] = {"seeds": SEEDS, "ddof": 0}
    if json_path.exists():
        merged.update(json.loads(json_path.read_text(encoding="utf-8")))
    for key in ("track_i", "track_j", "track_k", "track_l"):
        t_path = out_dir / f"results_9_11_{key}.json"
        if t_path.exists():
            t_data = json.loads(t_path.read_text(encoding="utf-8"))
            if key in t_data:
                merged[key] = t_data[key]
    if extra:
        merged.update(extra)
    merged["total_elapsed_seconds"] = float(
        sum(merged[k]["elapsed_seconds"] for k in ("track_i", "track_j", "track_k", "track_l") if k in merged)
    )
    json_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 9.11: Deep Multi-Class Scale, Cadence, & Hardware Readiness")
    parser.add_argument("--track", choices=["all", "i", "j", "k", "k3", "l"], default="all")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "results_9_11_scale.json"
    p910_path = out_dir.parent / "project_9_10_rebuttal_stress_tests" / "results_9_10_rebuttal.json"
    ref_910 = json.loads(p910_path.read_text(encoding="utf-8")) if p910_path.exists() else None

    if args.plot_only:
        payload = _merge_and_save(out_dir, json_path, ref_910)
        render_plot(out_dir, payload, ref_910)
        return

    t_all = time.time()
    runners = [
        ("i", "track_i", lambda: run_track_i_mechanisms(SEEDS), "Track I"),
        ("j", "track_j", lambda: run_track_j_parity(SEEDS, ref_910), "Track J"),
        ("k", "track_k", lambda: run_track_k_deep_scale(SEEDS), "Track K"),
        ("l", "track_l", lambda: run_track_l_hardware(SEEDS), "Track L"),
    ]
    payload: dict[str, Any] = _merge_and_save(out_dir, json_path, ref_910) if json_path.exists() else {"seeds": SEEDS, "ddof": 0}
    for flag, key, fn, label in runners:
        if args.track in {"all", flag}:
            res = fn()
            (out_dir / f"results_9_11_{key}.json").write_text(
                json.dumps({"seeds": SEEDS, "ddof": 0, key: res}, indent=2), encoding="utf-8"
            )
            payload = _merge_and_save(out_dir, json_path, ref_910, extra={key: res})
            print(f"[CHECKPOINT] Saved {label} to {json_path} and results_9_11_{key}.json")

    if args.track == "k3":
        tk_path = out_dir / "results_9_11_track_k.json"
        tk = json.loads(tk_path.read_text(encoding="utf-8"))["track_k"]
        t_k3 = time.time()
        torch.set_num_threads(4)
        tk["k3_mnist_cos12"] = _run_k3_mnist_cos12(SEEDS)
        tk["k3_elapsed_seconds"] = float(time.time() - t_k3)
        tk_path.write_text(json.dumps({"seeds": SEEDS, "ddof": 0, "track_k": tk}, indent=2), encoding="utf-8")
        payload = _merge_and_save(out_dir, json_path, ref_910, extra={"track_k": tk})
        print(f"[CHECKPOINT] Updated K3 in {tk_path} and {json_path}")

    payload = _merge_and_save(out_dir, json_path, ref_910)
    print(f"[OK] Saved Project 9.11 results: {json_path} (session {time.time() - t_all:.1f}s)")
    render_plot(out_dir, payload, ref_910)


if __name__ == "__main__":
    main()
