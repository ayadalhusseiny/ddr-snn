"""
Project 9.12: Neuromorphic Edge Precision (STE INT8 & Optimizer Memory),
Recurrent Spiking Weight Mirroring (WM-LIF) + Corollary 1 Signed Cancellation,
and Real Event-Camera Vision (N-MNIST) Evaluation.

Tracks (N=5 paired seeds, ddof=0, CPU threads=4 unless noted):
  M1: Straight-through INT8 QAT (STE) & Momentum-SGD / Zero-v_t MomSign / Zero-State Plain-SGD
      across Real SHD (8,156/2,264), SCFD (L=2, L=4), and Literal B=1 SCFD Streaming.
  M2: True recurrent spiking Weight Mirroring (WM-LIF, w_ff + w_rec probing) head-to-head
      against 1-phase covariant DDR on Official Real SHD, plus Corollary 1 signed inner-product
      <c_j, Pi_B W_hat> & 1/sqrt(K) RMS suppression audit across XOR (K=2), SCFD (K=20), SHD (K=20).
  M3: Real neuromorphic event-camera classification on full Official N-MNIST (60,000 train /
      10,000 test, 34x34x2 -> 17x17x2=578 channels via `tonic`) comparing DFA Fair, error-only DDR,
      covariant DDR, and WT-DFA.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import shutil
import sys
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

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ddr_lab.analysis import extract_feedback_tensors, paired_significance, svd_feedback_diagnostics
from ddr_lab.data.loaders import (
    generate_cochlear_shd_digits,
    generate_temporal_xor,
    load_nmnist_split,
    load_shd_split,
)
from ddr_lab.neurons.lif import lif_step, smooth_nmda_gate
from ddr_lab.plasticity.ddr import (
    DDRv4RecurrentSNN,
    quantize_symmetric,
    row_normalize,
)

SEEDS = [42, 7, 13, 99, 2024]
PAPER_FIGURES_DIR = REPO_ROOT / "papers" / "paper1_ddr_neurips2026" / "figures"


class STEOptimizerProxy:
    """
    Straight-Through Estimator (STE) wrapper preserving continuous shadow weights
    while computing forward LIF activations and local updates on symmetric INT8 weights.
    Optionally applies zero-2nd-moment `momsign` (1st-order EMA trace + sign step).
    """

    def __init__(
        self,
        inner_opt: torch.optim.Optimizer,
        params: list[torch.nn.Parameter],
        *,
        use_ste: bool = False,
        quant_bits: int = 8,
        use_momsign: bool = False,
        beta1: float = 0.9,
    ) -> None:
        self.inner_opt = inner_opt
        self.params = list(params)
        self.use_ste = use_ste
        self.quant_bits = quant_bits
        self.use_momsign = use_momsign
        self.beta1 = beta1
        self.shadow_W = [p.data.clone() for p in self.params] if use_ste else []
        self.m_bufs = [torch.zeros_like(p.data) for p in self.params] if use_momsign else []

    def zero_grad(self, set_to_none: bool = False) -> None:
        self.inner_opt.zero_grad(set_to_none=set_to_none)

    def apply_quantized_weights(self) -> None:
        if not self.use_ste:
            return
        with torch.no_grad():
            for p, sh in zip(self.params, self.shadow_W):
                p.data.copy_(quantize_symmetric(sh, self.quant_bits))

    def sync_shadow_weights(self) -> None:
        if not self.use_ste:
            return
        with torch.no_grad():
            for p, sh in zip(self.params, self.shadow_W):
                sh.copy_(p.data)

    def step(self) -> None:
        with torch.no_grad():
            if self.use_momsign:
                for p, mb in zip(self.params, self.m_bufs):
                    if p.grad is not None:
                        mb.mul_(self.beta1).add_(p.grad, alpha=1.0 - self.beta1)
                        p.grad.copy_(mb.sign())
            if self.use_ste:
                for p, sh in zip(self.params, self.shadow_W):
                    p.data.copy_(sh)
        self.inner_opt.step()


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


def _summarize_runs(runs_by_mode: dict[str, list[dict[str, Any]]], order: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in order:
        recs = runs_by_mode[m]
        fin = [r["final_acc"] for r in recs]
        pk = [r["peak_acc"] for r in recs]
        ep1 = [r["ep1_acc"] for r in recs]
        cos_f = np.array([r["cos_history"][-1] for r in recs], dtype=np.float64)
        dr_f = np.array([r["b_drift_rel_history"][-1] for r in recs], dtype=np.float64)
        er_f = np.array([r["b_erank_history"][-1] for r in recs], dtype=np.float64)
        entry: dict[str, Any] = {
            "final_acc": _summarize(fin),
            "peak_acc": _summarize(pk),
            "ep1_acc": _summarize(ep1),
            "cos_final_mean": [float(x) for x in cos_f.mean(axis=0)],
            "cos_final_std": [float(x) for x in cos_f.std(axis=0, ddof=0)],
            "drift_rel_final_mean": [float(x) for x in dr_f.mean(axis=0)],
            "erank_final_mean": [float(x) for x in er_f.mean(axis=0)],
            "mean_runtime_sec": float(np.mean([r["runtime_sec"] for r in recs])),
        }
        if "ep4_acc" in recs[0]:
            entry["ep4_acc"] = _summarize([r["ep4_acc"] for r in recs])
        if "ep12_acc" in recs[0]:
            entry["ep12_acc"] = _summarize([r["ep12_acc"] for r in recs])
        out[m] = entry
    return out


def _measure_cosines(model: DDRv4RecurrentSNN, feedback_mode: str) -> list[float]:
    if feedback_mode in {"sym_eprop", "symmetric"}:
        return [1.0 for _ in range(model.depth)]
    return [float(x) for x in model.get_alignment_cosines()]


@torch.no_grad()
def measure_cor1_signed_diagnostics(
    model: DDRv4RecurrentSNN,
    x_eval: torch.Tensor,
    *,
    gate_steepness: float = 1.2,
    cov_beta: float = 0.80,
) -> list[dict[str, float]]:
    """
    Measure Theorem 2 and Corollary 1 quantities per layer:
      - conservative Cauchy-Schwarz gamma_j = ||c_j||_2 / (sig_z^2 * r_j)
      - exact signed cross-product <c_j, Pi_{B_j} W_hat> vs self term sig_z^2 r_j sin^2(theta_j)
      - RMS(<c_j, u_j>) / RMS(||c_j||_2) compared against 1 / sqrt(K)
      - signed mean bias E[<c_j, u_j>] / RMS(||c_j||_2)
      - true net-positive drift neuron fraction P(self_term + signed_cross > 0).
    """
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
    layer_stats: list[dict[str, float]] = []
    for idx in range(model.depth):
        mat = sigma_mats[idx]
        w_t = w_eff_list[idx].t()  # [n_l, K]
        r_vec = w_t.norm(dim=1)
        b_hat = F.normalize(Bs[idx].detach(), dim=1)
        w_hat = F.normalize(w_t, dim=1)
        cos_th = (b_hat * w_hat).sum(dim=1).clamp(-1.0, 1.0)
        sin_sq = (1.0 - cos_th.pow(2)).clamp(min=0.0, max=1.0)
        sin_th = torch.sqrt(sin_sq)

        diag_sz = mat.diag().clamp(min=0.0)
        self_sig = diag_sz * r_vec
        self_drift = self_sig * sin_sq

        off_mat = mat - torch.diag(mat.diag())
        c_vec = off_mat @ w_t  # [n_l, K]
        c_norm = c_vec.norm(dim=1)

        # Tangent projection Pi_B W_hat = W_hat - cos(theta) * B_hat
        pi_w_hat = w_hat - cos_th.unsqueeze(1) * b_hat
        signed_cross = (c_vec * pi_w_hat).sum(dim=1)

        # Unit tangent vector u_j = Pi_B W_hat / sin(theta_j) where sin(theta_j) > 1e-6
        u_vec = pi_w_hat / sin_th.clamp(min=1e-6).unsqueeze(1)
        u_proj = (c_vec * u_vec).sum(dim=1)

        active = (self_sig > 1e-12) & (sin_th > 1e-4)
        n_act = int(active.sum().item())
        if n_act == 0:
            layer_stats.append(
                {
                    "n_out": n_out,
                    "n_active": 0,
                    "median_gamma_cs": float("nan"),
                    "frac_cs_positive": 0.0,
                    "frac_actual_net_positive": 0.0,
                    "rms_c_norm": 0.0,
                    "rms_u_proj": 0.0,
                    "rms_compression_ratio": 0.0,
                    "theoretical_inv_sqrt_k": 1.0 / math.sqrt(n_out),
                    "signed_mean_over_rms_c": 0.0,
                    "median_signed_total_over_self": 0.0,
                }
            )
            continue

        ratios = c_norm[active] / self_sig[active]
        cs_positive = sin_th[active] > ratios
        actual_net_drift = self_drift[active] + signed_cross[active]
        rms_c = float(torch.sqrt(c_norm[active].pow(2).mean()).item())
        rms_u = float(torch.sqrt(u_proj[active].pow(2).mean()).item())
        signed_mean_u = float(u_proj[active].mean().item())

        layer_stats.append(
            {
                "n_out": n_out,
                "n_active": n_act,
                "median_gamma_cs": float(ratios.median().item()),
                "frac_cs_positive": float(cs_positive.float().mean().item()),
                "frac_actual_net_positive": float((actual_net_drift > 0.0).float().mean().item()),
                "rms_c_norm": rms_c,
                "rms_u_proj": rms_u,
                "rms_compression_ratio": float(rms_u / max(rms_c, 1e-12)),
                "theoretical_inv_sqrt_k": float(1.0 / math.sqrt(n_out)),
                "signed_mean_over_rms_c": float(signed_mean_u / max(rms_c, 1e-12)),
                "median_signed_total_over_self": float((actual_net_drift / self_drift[active].clamp(min=1e-12)).median().item()),
            }
        )
    return layer_stats


def _train_sequence_run(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    *,
    seed: int,
    mode_name: str,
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
    cosine_eta_min: float | None,
    optimizer_type: str = "adam",  # "adam", "momsgd", "plainsgd", "momsign"
    eta_B0: float = 0.35,
    anneal: float = 0.90,
    adapt_B: bool = True,
    feedback_mode: str = "ddr",
    cov_weight: float = 1.0,
    err_b_weight: float = 1.0,
    oja_decorrelate: bool = True,
    anchor_decay: float = 3e-4,
    gate_steepness: float = 1.2,
    use_readout_trace: bool = True,
    cov_centering_mode: str = "batch",
    tonic_beta: float = 0.96,
    use_ste: bool = False,
    quant_bits: int = 8,
    wm_probe_sigma: float = 0.30,
    wm_eta0: float = 0.08,
    wm_do_rownorm: bool = True,
    wm_eval_cor1: bool = False,
    cor1_eval_x: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Unified deterministic runner for Track M1, M2, and M3."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()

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
    diag_mode = "symmetric" if feedback_mode in {"sym_eprop", "symmetric"} else "ddr"
    ref_bs = extract_feedback_tensors(model, mode=diag_mode)

    params = list(model.parameters())
    if optimizer_type == "adam":
        base_opt: torch.optim.Optimizer = torch.optim.Adam(params, lr=lr)
    elif optimizer_type == "momsgd":
        base_opt = torch.optim.SGD(params, lr=lr, momentum=0.9)
    elif optimizer_type in {"plainsgd", "momsign"}:
        base_opt = torch.optim.SGD(params, lr=lr, momentum=0.0)
    else:
        raise ValueError(f"Unsupported optimizer_type: {optimizer_type}")

    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(base_opt, T_max=epochs, eta_min=cosine_eta_min)
        if cosine_eta_min is not None
        else None
    )

    if use_ste or optimizer_type == "momsign":
        opt_obj: Any = STEOptimizerProxy(
            base_opt,
            params,
            use_ste=use_ste,
            quant_bits=quant_bits,
            use_momsign=(optimizer_type == "momsign"),
            beta1=0.9,
        )
    else:
        opt_obj = base_opt

    shadow_B = [b.data.clone() for b in model._get_buffer_list("B")] if use_ste else []
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True, generator=gen)

    acc_hist: list[float] = []
    cos_hist: list[list[float]] = []
    drift_hist: list[list[float]] = []
    erank_hist: list[list[float]] = []
    is_wm_lif = feedback_mode == "wm_lif"
    train_fb_mode = "dfa" if is_wm_lif else feedback_mode
    thrs = model._get_buffer_list("thr")
    Bs = model._get_buffer_list("B")

    for ep in range(1, epochs + 1):
        eta_ep = eta_B0 * (anneal ** (ep - 1)) if adapt_B else 0.0
        ewm_ep = wm_eta0 * (0.90 ** (ep - 1))
        for xb, yb in loader:
            qB0: list[torch.Tensor] = []
            if use_ste:
                opt_obj.apply_quantized_weights()
                with torch.no_grad():
                    qB0 = [quantize_symmetric(sb, quant_bits) for sb in shadow_B]
                    for b_buf, qb in zip(Bs, qB0):
                        b_buf.copy_(qb)

            model.local_train_step(
                xb,
                yb,
                opt_obj,
                decision_start=decision_start,
                eta_B=0.0 if is_wm_lif else eta_ep,
                beta=0.85,
                beta_ap=0.92,
                adapt_B=(False if is_wm_lif else adapt_B),
                gate_mode="v4",
                oja_decorrelate=(False if is_wm_lif else oja_decorrelate),
                anchor_decay=(0.0 if is_wm_lif else anchor_decay),
                epsi_decay=0.0,
                use_readout_trace=use_readout_trace,
                depth_scale_lr=True,
                gate_steepness=gate_steepness,
                feedback_mode=train_fb_mode,
                cov_weight=(0.0 if is_wm_lif else cov_weight),
                cov_beta=0.80,
                err_b_weight=err_b_weight,
                cov_centering_mode=cov_centering_mode,
                tonic_beta=tonic_beta,
                feedback_update_cadence="per_step",
                cov_norm_mode="mean_row",
            )

            if is_wm_lif:
                # Phase 2 (Sleep/Noise-Probing Mirror Phase): recurrent LIF propagation with w_ff + w_rec
                with torch.no_grad():
                    probe_x = xb[: min(64, int(xb.shape[0]))]
                    bsz_p, steps_p, _ = probe_x.shape
                    v0 = [torch.zeros(bsz_p, h) for h in model.hidden_dims]
                    z0 = [torch.zeros(bsz_p, h) for h in model.hidden_dims]
                    v_base_hist: list[list[torch.Tensor]] = [[] for _ in range(model.depth)]
                    z_base_hist: list[list[torch.Tensor]] = [[] for _ in range(model.depth)]
                    y_base_sum = torch.zeros(bsz_p, n_out)
                    for t in range(steps_p):
                        inp = probe_x[:, t, :]
                        for l_idx in range(model.depth):
                            cur = inp @ model.w_ff[l_idx].t() + z0[l_idx] @ model.w_rec[l_idx].t()
                            v0[l_idx], z0[l_idx] = lif_step(v0[l_idx], z0[l_idx], cur, model.alpha, thrs[l_idx])
                            v_base_hist[l_idx].append(v0[l_idx])
                            z_base_hist[l_idx].append(z0[l_idx])
                            inp = z0[l_idx]
                        if t >= decision_start:
                            y_base_sum += z0[-1] @ model.w_out.t()
                    y_base = y_base_sum / float(max(1, steps_p - decision_start))
                    pre_idx = max(0, decision_start - 1)
                    for l_idx in range(model.depth):
                        xi = torch.randn(bsz_p, model.hidden_dims[l_idx]) * wm_probe_sigma
                        vp = [v_base_hist[k][pre_idx].clone() for k in range(model.depth)]
                        zp = [z_base_hist[k][pre_idx].clone() for k in range(model.depth)]
                        y_pert_sum = torch.zeros(bsz_p, n_out)
                        for t in range(decision_start, steps_p):
                            src = z_base_hist[l_idx - 1][t] if l_idx > 0 else probe_x[:, t, :]
                            cur_l = src @ model.w_ff[l_idx].t() + zp[l_idx] @ model.w_rec[l_idx].t() + xi
                            vp[l_idx], zp[l_idx] = lif_step(vp[l_idx], zp[l_idx], cur_l, model.alpha, thrs[l_idx])
                            inp_dn = zp[l_idx]
                            for k in range(l_idx + 1, model.depth):
                                cur_k = inp_dn @ model.w_ff[k].t() + zp[k] @ model.w_rec[k].t()
                                vp[k], zp[k] = lif_step(vp[k], zp[k], cur_k, model.alpha, thrs[k])
                                inp_dn = zp[k]
                            y_pert_sum += inp_dn @ model.w_out.t()
                        dy = (y_pert_sum / float(max(1, steps_p - decision_start))) - y_base
                        corr = (xi.t() @ dy) / (float(bsz_p) * (wm_probe_sigma ** 2))
                        b_new = 0.9 * Bs[l_idx].data + ewm_ep * corr
                        if wm_do_rownorm:
                            Bs[l_idx].data.copy_(row_normalize(b_new, feedback_radius))
                        else:
                            Bs[l_idx].data.copy_(b_new)

            if use_ste:
                opt_obj.sync_shadow_weights()
                with torch.no_grad():
                    for i_b, b_buf in enumerate(Bs):
                        delta_b = b_buf.data - qB0[i_b]
                        shadow_B[i_b].copy_(row_normalize(shadow_B[i_b] + delta_b, feedback_radius))

        if sched is not None:
            sched.step()

        if use_ste:
            opt_obj.apply_quantized_weights()
            with torch.no_grad():
                for b_buf, sb in zip(Bs, shadow_B):
                    b_buf.copy_(quantize_symmetric(sb, quant_bits))

        # Evaluate in mini-batches if test set is large (e.g., 10,000 N-MNIST) to keep peak RAM low
        if int(X_te.shape[0]) > 2500:
            c_tot, n_tot = 0.0, 0
            for st_i in range(0, int(X_te.shape[0]), 512):
                xb_te = X_te[st_i : st_i + 512]
                yb_te = y_te[st_i : st_i + 512]
                bs_te = int(yb_te.shape[0])
                c_tot += model.evaluate(xb_te, yb_te, decision_start=decision_start) * bs_te
                n_tot += bs_te
            acc = float((c_tot / max(1, n_tot)) * 100.0)
        else:
            acc = float(model.evaluate(X_te, y_te, decision_start=decision_start) * 100.0)

        acc_hist.append(acc)
        cos_hist.append(_measure_cosines(model, feedback_mode))
        diag = svd_feedback_diagnostics(model, mode=diag_mode, ref_bs=ref_bs)
        drift_hist.append([float(v) for v in diag["drift_rel"]])
        erank_hist.append([float(v) for v in diag["erank"]])

    runtime = float(time.time() - t0)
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
        "runtime_sec": runtime,
    }
    if epochs >= 4:
        rec["ep4_acc"] = float(acc_hist[3])
    if epochs >= 12:
        rec["ep12_acc"] = float(acc_hist[11])
    if wm_eval_cor1 and cor1_eval_x is not None:
        if use_ste:
            opt_obj.apply_quantized_weights()
        rec["cor1_layers"] = measure_cor1_signed_diagnostics(model, cor1_eval_x, gate_steepness=gate_steepness)

    del model, opt_obj, base_opt, sched, loader
    gc.collect()
    return rec


def run_track_m1_quant_sgd(seeds: list[int]) -> dict[str, Any]:
    """Track M1: Straight-through INT8 QAT & Momentum-SGD / Zero-v_t MomSign / Zero-State Plain-SGD."""
    print("\n" + "=" * 78)
    print("TRACK M1: STE INT8 QAT + PURE SGD / ZEROS-V_T MOMSIGN HARDWARE ABLATIONS")
    print("=" * 78)
    t0 = time.time()
    torch.set_num_threads(4)

    # M1a: Official Real SHD (8,156/2,264, 15 ep, matched 9.8/9.11 Track L)
    X_s_tr, y_s_tr = load_shd_split("train", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    X_s_te, y_s_te = load_shd_split("test", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)

    m1a_specs = [
        ("adam_ste8_dfa", dict(optimizer_type="adam", lr=0.009, cosine_eta_min=1e-3, adapt_B=False, feedback_mode="dfa", cov_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, eta_B0=0.0, use_ste=True)),
        ("adam_ste8_cov", dict(optimizer_type="adam", lr=0.009, cosine_eta_min=1e-3, adapt_B=True, feedback_mode="ddr", cov_weight=1.0, oja_decorrelate=True, anchor_decay=3e-4, eta_B0=0.35, use_ste=True)),
        ("momsgd_fp32_cov", dict(optimizer_type="momsgd", lr=0.14, cosine_eta_min=0.015, adapt_B=True, feedback_mode="ddr", cov_weight=1.0, oja_decorrelate=True, anchor_decay=3e-4, eta_B0=0.35, use_ste=False)),
        ("momsign_fp32_dfa", dict(optimizer_type="momsign", lr=0.003, cosine_eta_min=3e-4, adapt_B=False, feedback_mode="dfa", cov_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, eta_B0=0.0, use_ste=False)),
        ("momsign_fp32_cov", dict(optimizer_type="momsign", lr=0.003, cosine_eta_min=3e-4, adapt_B=True, feedback_mode="ddr", cov_weight=1.0, oja_decorrelate=True, anchor_decay=3e-4, eta_B0=0.35, use_ste=False)),
        ("momsign_ste8_cov", dict(optimizer_type="momsign", lr=0.003, cosine_eta_min=3e-4, adapt_B=True, feedback_mode="ddr", cov_weight=1.0, oja_decorrelate=True, anchor_decay=3e-4, eta_B0=0.35, use_ste=True)),
    ]
    m1a_runs: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in m1a_specs}
    for name, kw in m1a_specs:
        for seed in seeds:
            rec = _train_sequence_run(
                X_s_tr, y_s_tr, X_s_te, y_s_te,
                seed=seed, mode_name=name, n_in=140, hidden_dims=(128, 64), n_out=20,
                alpha=0.90, threshold_lr=0.002, feedback_radius=0.35, max_rec_norm=2.5,
                rec_init_scale=0.35, use_leaky_readout=True, decision_start=20,
                batch_size=160, epochs=15, anneal=0.90, gate_steepness=1.2, **kw,
            )
            m1a_runs[name].append(rec)
        fin = [r["final_acc"] for r in m1a_runs[name]]
        c_end = np.mean([r["cos_history"][-1] for r in m1a_runs[name]], axis=0)
        print(f"  [M1a SHD] {name:<18} | fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}% cos={[round(float(x),3) for x in c_end]}", flush=True)

    m1a_order = [n for n, _ in m1a_specs]
    m1a_out = {
        "runs": m1a_runs,
        "stats": _summarize_runs(m1a_runs, m1a_order),
        "paired": {
            "adam_ste8_cov_vs_dfa": _paired_summary([r["final_acc"] for r in m1a_runs["adam_ste8_cov"]], [r["final_acc"] for r in m1a_runs["adam_ste8_dfa"]]),
            "momsign_cov_vs_dfa": _paired_summary([r["final_acc"] for r in m1a_runs["momsign_fp32_cov"]], [r["final_acc"] for r in m1a_runs["momsign_fp32_dfa"]]),
            "momsign_ste8_vs_fp32": _paired_summary([r["final_acc"] for r in m1a_runs["momsign_ste8_cov"]], [r["final_acc"] for r in m1a_runs["momsign_fp32_cov"]]),
        },
    }
    del X_s_tr, y_s_tr, X_s_te, y_s_te
    gc.collect()

    # M1b: 20-Class SCFD (L=2, L=4, and Literal B=1 Streaming without Adam)
    X_c_tr, y_c_tr = generate_cochlear_shd_digits(n_samples=1600, num_steps=25, n_channels=70, n_classes=20, seed=10, split="train")
    X_c_te, y_c_te = generate_cochlear_shd_digits(n_samples=400, num_steps=25, n_channels=70, n_classes=20, seed=20, split="test")

    m1b_l2_specs = [
        ("momsgd_dfa_l2", dict(optimizer_type="momsgd", lr=0.18, cosine_eta_min=0.02, adapt_B=False, feedback_mode="dfa", cov_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, eta_B0=0.0, use_ste=False)),
        ("momsgd_cov_l2", dict(optimizer_type="momsgd", lr=0.18, cosine_eta_min=0.02, adapt_B=True, feedback_mode="ddr", cov_weight=1.0, oja_decorrelate=True, anchor_decay=3e-4, eta_B0=0.15, use_ste=False)),
        ("plainsgd_cov_l2", dict(optimizer_type="plainsgd", lr=0.75, cosine_eta_min=0.08, adapt_B=True, feedback_mode="ddr", cov_weight=1.0, oja_decorrelate=True, anchor_decay=3e-4, eta_B0=0.15, use_ste=False)),
        ("momsgd_ste8_cov_l2", dict(optimizer_type="momsgd", lr=0.18, cosine_eta_min=0.02, adapt_B=True, feedback_mode="ddr", cov_weight=1.0, oja_decorrelate=True, anchor_decay=3e-4, eta_B0=0.15, use_ste=True)),
    ]
    m1b_l2_runs: dict[str, list[dict[str, Any]]] = {n: [] for n, _ in m1b_l2_specs}
    for name, kw in m1b_l2_specs:
        for seed in seeds:
            rec = _train_sequence_run(
                X_c_tr, y_c_tr, X_c_te, y_c_te,
                seed=seed, mode_name=name, n_in=70, hidden_dims=(128, 64), n_out=20,
                alpha=0.90, threshold_lr=0.0, feedback_radius=0.12, max_rec_norm=2.5,
                rec_init_scale=0.25, use_leaky_readout=True, decision_start=18,
                batch_size=64, epochs=12, anneal=0.85, gate_steepness=1.1, **kw,
            )
            m1b_l2_runs[name].append(rec)
        fin = [r["final_acc"] for r in m1b_l2_runs[name]]
        print(f"  [M1b SCFD L=2] {name:<20} | fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}%", flush=True)

    m1b_l4_specs = [
        ("momsgd_dfa_l4", dict(optimizer_type="momsgd", lr=0.18, cosine_eta_min=0.02, adapt_B=False, feedback_mode="dfa", cov_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, eta_B0=0.0)),
        ("momsgd_cov_l4", dict(optimizer_type="momsgd", lr=0.18, cosine_eta_min=0.02, adapt_B=True, feedback_mode="ddr", cov_weight=1.0, oja_decorrelate=True, anchor_decay=3e-4, eta_B0=0.22)),
    ]
    m1b_l4_runs: dict[str, list[dict[str, Any]]] = {n: [] for n, _ in m1b_l4_specs}
    for name, kw in m1b_l4_specs:
        for seed in seeds:
            rec = _train_sequence_run(
                X_c_tr, y_c_tr, X_c_te, y_c_te,
                seed=seed, mode_name=name, n_in=70, hidden_dims=(128, 96, 64, 48), n_out=20,
                alpha=0.90, threshold_lr=0.0, feedback_radius=0.12, max_rec_norm=2.5,
                rec_init_scale=0.25, use_leaky_readout=True, decision_start=18,
                batch_size=64, epochs=15, anneal=0.88, gate_steepness=1.1, **kw,
            )
            m1b_l4_runs[name].append(rec)
        fin = [r["final_acc"] for r in m1b_l4_runs[name]]
        print(f"  [M1b SCFD L=4] {name:<20} | fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}%", flush=True)

    # Literal B=1 streaming (4 ep = 6,400 single-sample updates/seed, tonic centering, threads=1) using Pure Momentum-SGD & Zero-Buffer Plain-SGD
    torch.set_num_threads(1)
    m1b_b1_specs = [
        ("momsgd_b1_dfa", dict(optimizer_type="momsgd", lr=0.015, cosine_eta_min=0.002, adapt_B=False, feedback_mode="dfa", cov_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, eta_B0=0.0, cov_centering_mode="batch")),
        ("momsgd_b1_cov_tonic", dict(optimizer_type="momsgd", lr=0.015, cosine_eta_min=0.002, adapt_B=True, feedback_mode="ddr", cov_weight=1.0, oja_decorrelate=True, anchor_decay=2e-4, eta_B0=0.025, cov_centering_mode="tonic")),
        ("plainsgd_b1_cov_tonic", dict(optimizer_type="plainsgd", lr=0.14, cosine_eta_min=0.02, adapt_B=True, feedback_mode="ddr", cov_weight=1.0, oja_decorrelate=True, anchor_decay=2e-4, eta_B0=0.025, cov_centering_mode="tonic")),
    ]
    m1b_b1_runs: dict[str, list[dict[str, Any]]] = {n: [] for n, _ in m1b_b1_specs}
    for name, kw in m1b_b1_specs:
        for seed in seeds:
            rec = _train_sequence_run(
                X_c_tr, y_c_tr, X_c_te, y_c_te,
                seed=seed, mode_name=name, n_in=70, hidden_dims=(128, 64), n_out=20,
                alpha=0.90, threshold_lr=0.0, feedback_radius=0.12, max_rec_norm=2.5,
                rec_init_scale=0.25, use_leaky_readout=True, decision_start=18,
                batch_size=1, epochs=4, anneal=0.80, gate_steepness=1.1, **kw,
            )
            m1b_b1_runs[name].append(rec)
        ep1 = [r["ep1_acc"] for r in m1b_b1_runs[name]]
        fin = [r["final_acc"] for r in m1b_b1_runs[name]]
        print(f"  [M1b B=1]      {name:<20} | ep1={np.mean(ep1):5.2f}% fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}%", flush=True)
    torch.set_num_threads(4)

    elapsed = float(time.time() - t0)
    print(f"Track M1 finished in {elapsed:.1f}s")
    return {
        "elapsed_seconds": elapsed,
        "m1a_real_shd": m1a_out,
        "m1b_scfd_l2": {
            "runs": m1b_l2_runs,
            "stats": _summarize_runs(m1b_l2_runs, [n for n, _ in m1b_l2_specs]),
            "paired": {
                "momsgd_cov_vs_dfa": _paired_summary([r["final_acc"] for r in m1b_l2_runs["momsgd_cov_l2"]], [r["final_acc"] for r in m1b_l2_runs["momsgd_dfa_l2"]]),
                "plainsgd_cov_vs_dfa": _paired_summary([r["final_acc"] for r in m1b_l2_runs["plainsgd_cov_l2"]], [r["final_acc"] for r in m1b_l2_runs["momsgd_dfa_l2"]]),
                "momsgd_ste8_vs_fp32": _paired_summary([r["final_acc"] for r in m1b_l2_runs["momsgd_ste8_cov_l2"]], [r["final_acc"] for r in m1b_l2_runs["momsgd_cov_l2"]]),
            },
        },
        "m1b_scfd_l4": {
            "runs": m1b_l4_runs,
            "stats": _summarize_runs(m1b_l4_runs, [n for n, _ in m1b_l4_specs]),
            "paired": {
                "momsgd_l4_cov_vs_dfa": _paired_summary([r["final_acc"] for r in m1b_l4_runs["momsgd_cov_l4"]], [r["final_acc"] for r in m1b_l4_runs["momsgd_dfa_l4"]]),
            },
        },
        "m1b_scfd_b1_streaming": {
            "runs": m1b_b1_runs,
            "stats": _summarize_runs(m1b_b1_runs, [n for n, _ in m1b_b1_specs]),
            "paired": {
                "momsgd_b1_cov_vs_dfa": _paired_summary([r["final_acc"] for r in m1b_b1_runs["momsgd_b1_cov_tonic"]], [r["final_acc"] for r in m1b_b1_runs["momsgd_b1_dfa"]]),
                "plainsgd_b1_cov_vs_dfa": _paired_summary([r["final_acc"] for r in m1b_b1_runs["plainsgd_b1_cov_tonic"]], [r["final_acc"] for r in m1b_b1_runs["momsgd_b1_dfa"]]),
                "momsgd_b1_ep1_vs_dfa": _paired_summary([r["ep1_acc"] for r in m1b_b1_runs["momsgd_b1_cov_tonic"]], [r["ep1_acc"] for r in m1b_b1_runs["momsgd_b1_dfa"]]),
            },
        },
    }


def run_track_m2_wm_cor1(seeds: list[int]) -> dict[str, Any]:
    """Track M2: Recurrent Spiking WM-LIF vs 1-Phase Covariant DDR + Corollary 1 Signed Cancellation Audit."""
    print("\n" + "=" * 78)
    print("TRACK M2: RECURRENT WM-LIF HEAD-TO-HEAD & COROLLARY 1 SIGNED AUDIT")
    print("=" * 78)
    t0 = time.time()
    torch.set_num_threads(4)

    X_s_tr, y_s_tr = load_shd_split("train", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    X_s_te, y_s_te = load_shd_split("test", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    cor_shd_eval = X_s_te[:512]

    m2a_specs = [
        ("dfa_fair", dict(feedback_mode="dfa", adapt_B=False, cov_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, eta_B0=0.0, wm_do_rownorm=True, wm_eval_cor1=False)),
        ("ddr_v4_cov", dict(feedback_mode="ddr", adapt_B=True, cov_weight=1.0, oja_decorrelate=True, anchor_decay=3e-4, eta_B0=0.35, wm_do_rownorm=True, wm_eval_cor1=True)),
        ("wm_lif_norm", dict(feedback_mode="wm_lif", adapt_B=True, cov_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, eta_B0=0.0, wm_do_rownorm=True, wm_eval_cor1=False)),
        ("wm_lif_unnorm", dict(feedback_mode="wm_lif", adapt_B=True, cov_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, eta_B0=0.0, wm_do_rownorm=False, wm_eval_cor1=False)),
    ]
    m2a_runs: dict[str, list[dict[str, Any]]] = {n: [] for n, _ in m2a_specs}
    for name, kw in m2a_specs:
        for seed in seeds:
            rec = _train_sequence_run(
                X_s_tr, y_s_tr, X_s_te, y_s_te,
                seed=seed, mode_name=name, n_in=140, hidden_dims=(128, 64), n_out=20,
                alpha=0.90, threshold_lr=0.002, feedback_radius=0.35, max_rec_norm=2.5,
                rec_init_scale=0.35, use_leaky_readout=True, decision_start=20,
                batch_size=160, epochs=15, lr=0.009, cosine_eta_min=1e-3, optimizer_type="adam",
                anneal=0.90, gate_steepness=1.2, cor1_eval_x=cor_shd_eval, **kw,
            )
            m2a_runs[name].append(rec)
        fin = [r["final_acc"] for r in m2a_runs[name]]
        rt = np.mean([r["runtime_sec"] for r in m2a_runs[name]])
        c_end = np.mean([r["cos_history"][-1] for r in m2a_runs[name]], axis=0)
        print(f"  [M2a SHD] {name:<15} | fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}% cos={[round(float(x),3) for x in c_end]} | t={rt:.1f}s/run", flush=True)

    # M2b: Corollary 1 Direct Signed Cross-Product Audit on XOR L=4 (K=2) & SCFD L=2 (K=20)
    # Real SHD (K=20) comes straight from m2a_runs["ddr_v4_cov"]!
    xor_runs = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        X_x_tr, y_x_tr = generate_temporal_xor(batch_size=640, num_steps=20, seed=seed)
        X_x_te, y_x_te = generate_temporal_xor(batch_size=640, num_steps=20, seed=seed + 10000)
        xor_runs.append(
            _train_sequence_run(
                X_x_tr, y_x_tr, X_x_te, y_x_te,
                seed=seed, mode_name="xor_l4_cov", n_in=5, hidden_dims=(32, 32, 32, 32), n_out=2,
                alpha=0.92, threshold_lr=0.0, feedback_radius=0.10, max_rec_norm=2.5,
                rec_init_scale=0.15, use_leaky_readout=False, decision_start=14,
                batch_size=64, epochs=35, lr=0.008, cosine_eta_min=None, optimizer_type="adam",
                anneal=0.90, eta_B0=0.20, adapt_B=True, feedback_mode="ddr", cov_weight=1.0,
                oja_decorrelate=False, anchor_decay=1e-4, gate_steepness=1.0, use_readout_trace=False,
                wm_eval_cor1=True, cor1_eval_x=X_x_te[:512],
            )
        )
    X_c_tr, y_c_tr = generate_cochlear_shd_digits(n_samples=1600, num_steps=25, n_channels=70, n_classes=20, seed=10, split="train")
    X_c_te, y_c_te = generate_cochlear_shd_digits(n_samples=400, num_steps=25, n_channels=70, n_classes=20, seed=20, split="test")
    scfd_runs = [
        _train_sequence_run(
            X_c_tr, y_c_tr, X_c_te, y_c_te,
            seed=seed, mode_name="scfd_l2_cov", n_in=70, hidden_dims=(128, 64), n_out=20,
            alpha=0.90, threshold_lr=0.0, feedback_radius=0.12, max_rec_norm=2.5,
            rec_init_scale=0.25, use_leaky_readout=True, decision_start=18,
            batch_size=64, epochs=12, lr=0.012, cosine_eta_min=None, optimizer_type="adam",
            anneal=0.85, eta_B0=0.15, adapt_B=True, feedback_mode="ddr", cov_weight=1.0,
            oja_decorrelate=True, anchor_decay=3e-4, gate_steepness=1.1, use_readout_trace=True,
            wm_eval_cor1=True, cor1_eval_x=X_c_te,
        )
        for seed in seeds
    ]

    def _agg_cor1(runs_list: list[dict[str, Any]]) -> list[dict[str, float]]:
        n_layers = len(runs_list[0]["cor1_layers"])
        keys = [
            "n_out", "median_gamma_cs", "frac_cs_positive", "frac_actual_net_positive",
            "rms_c_norm", "rms_u_proj", "rms_compression_ratio", "theoretical_inv_sqrt_k",
            "signed_mean_over_rms_c", "median_signed_total_over_self",
        ]
        out_l = []
        for li in range(n_layers):
            row = {"layer": li + 1}
            for k in keys:
                vals = [r["cor1_layers"][li][k] for r in runs_list]
                row[k] = float(np.nanmean(vals))
            out_l.append(row)
        return out_l

    cor1_audit = {
        "xor_l4_k2": _agg_cor1(xor_runs),
        "scfd_l2_k20": _agg_cor1(scfd_runs),
        "real_shd_l2_k20": _agg_cor1(m2a_runs["ddr_v4_cov"]),
    }
    for task_k, rows_l in cor1_audit.items():
        for row in rows_l:
            print(
                f"  [Cor1 {task_k:<15} L{row['layer']}] K={int(row['n_out']):2d} | "
                f"gamma_CS={row['median_gamma_cs']:.2f} (CS>0: {100*row['frac_cs_positive']:4.1f}%) | "
                f"Actual>0: {100*row['frac_actual_net_positive']:5.1f}% | "
                f"RMS ratio={row['rms_compression_ratio']:.3f} vs 1/sqrt(K)={row['theoretical_inv_sqrt_k']:.3f} | "
                f"mean_sign/RMS={row['signed_mean_over_rms_c']:+.3f}",
                flush=True,
            )

    elapsed = float(time.time() - t0)
    print(f"Track M2 finished in {elapsed:.1f}s")
    return {
        "elapsed_seconds": elapsed,
        "m2a_wm_lif": {
            "runs": m2a_runs,
            "stats": _summarize_runs(m2a_runs, [n for n, _ in m2a_specs]),
            "paired": {
                "cov_vs_wm_norm": _paired_summary([r["final_acc"] for r in m2a_runs["ddr_v4_cov"]], [r["final_acc"] for r in m2a_runs["wm_lif_norm"]]),
                "cov_vs_wm_unnorm": _paired_summary([r["final_acc"] for r in m2a_runs["ddr_v4_cov"]], [r["final_acc"] for r in m2a_runs["wm_lif_unnorm"]]),
                "wm_norm_vs_dfa": _paired_summary([r["final_acc"] for r in m2a_runs["wm_lif_norm"]], [r["final_acc"] for r in m2a_runs["dfa_fair"]]),
            },
        },
        "m2b_cor1_audit": cor1_audit,
    }


def run_track_m3_nmnist(seeds: list[int]) -> dict[str, Any]:
    """Track M3: Real Neuromorphic Event-Camera Benchmark on Full Official N-MNIST (60,000 / 10,000)."""
    print("\n" + "=" * 78)
    print("TRACK M3: REAL NEUROMORPHIC EVENT-CAMERA VISION (OFFICIAL N-MNIST 60k/10k)")
    print("=" * 78)
    t0 = time.time()
    torch.set_num_threads(4)

    X_nm_tr, y_nm_tr = load_nmnist_split("train", num_steps=20, spatial_pool=2, count_mode="log1p", max_samples=None)
    X_nm_te, y_nm_te = load_nmnist_split("test", num_steps=20, spatial_pool=2, count_mode="log1p", max_samples=None)
    print(f"  Loaded N-MNIST: train={tuple(X_nm_tr.shape)}, test={tuple(X_nm_te.shape)}", flush=True)

    m3_specs = [
        ("dfa_fair", dict(feedback_mode="dfa", adapt_B=False, cov_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, eta_B0=0.0)),
        ("ddr_v4", dict(feedback_mode="ddr", adapt_B=True, cov_weight=0.0, oja_decorrelate=True, anchor_decay=3e-4, eta_B0=0.22)),
        ("ddr_v4_cov", dict(feedback_mode="ddr", adapt_B=True, cov_weight=1.0, oja_decorrelate=True, anchor_decay=3e-4, eta_B0=0.22)),
        ("wt_dfa", dict(feedback_mode="symmetric", adapt_B=False, cov_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, eta_B0=0.0)),
    ]
    m3_runs: dict[str, list[dict[str, Any]]] = {n: [] for n, _ in m3_specs}
    for name, kw in m3_specs:
        for seed in seeds:
            rec = _train_sequence_run(
                X_nm_tr, y_nm_tr, X_nm_te, y_nm_te,
                seed=seed, mode_name=name, n_in=578, hidden_dims=(128, 64), n_out=10,
                alpha=0.90, threshold_lr=0.001, feedback_radius=0.20, max_rec_norm=2.5,
                rec_init_scale=0.30, use_leaky_readout=True, decision_start=14,
                batch_size=384, epochs=8, lr=0.009, cosine_eta_min=1e-3, optimizer_type="adam",
                anneal=0.88, gate_steepness=1.1, **kw,
            )
            m3_runs[name].append(rec)
        fin = [r["final_acc"] for r in m3_runs[name]]
        ep1 = [r["ep1_acc"] for r in m3_runs[name]]
        c_end = np.mean([r["cos_history"][-1] for r in m3_runs[name]], axis=0)
        rt = np.mean([r["runtime_sec"] for r in m3_runs[name]])
        print(f"  [M3 N-MNIST] {name:<12} | ep1={np.mean(ep1):5.2f}% fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}% cos={[round(float(x),3) for x in c_end]} | t={rt:.1f}s/run", flush=True)

    del X_nm_tr, y_nm_tr, X_nm_te, y_nm_te
    gc.collect()
    elapsed = float(time.time() - t0)
    print(f"Track M3 finished in {elapsed:.1f}s")
    return {
        "elapsed_seconds": elapsed,
        "dataset_info": {"train_samples": 60000, "test_samples": 10000, "num_steps": 20, "channels": 578},
        "runs": m3_runs,
        "stats": _summarize_runs(m3_runs, [n for n, _ in m3_specs]),
        "paired": {
            "cov_vs_dfa_fair": _paired_summary([r["final_acc"] for r in m3_runs["ddr_v4_cov"]], [r["final_acc"] for r in m3_runs["dfa_fair"]]),
            "cov_vs_ddr_v4": _paired_summary([r["final_acc"] for r in m3_runs["ddr_v4_cov"]], [r["final_acc"] for r in m3_runs["ddr_v4"]]),
            "cov_vs_wt_dfa": _paired_summary([r["final_acc"] for r in m3_runs["ddr_v4_cov"]], [r["final_acc"] for r in m3_runs["wt_dfa"]]),
            "cov_ep1_vs_dfa": _paired_summary([r["ep1_acc"] for r in m3_runs["ddr_v4_cov"]], [r["ep1_acc"] for r in m3_runs["dfa_fair"]]),
        },
    }


def render_plot(out_dir: Path, payload: dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 10.6, "axes.labelsize": 9.5})
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=240)

    # Panel A: Track M1a Official Real SHD STE INT8 & Optimizer Memory
    ax = axes[0, 0]
    m1a = payload.get("track_m1_quant_sgd", {}).get("m1a_real_shd", {}).get("stats", {})
    if m1a:
        m_keys = ["adam_ste8_dfa", "adam_ste8_cov", "momsgd_fp32_cov", "momsign_fp32_dfa", "momsign_fp32_cov", "momsign_ste8_cov"]
        m_lbls = ["DFA\nSTE8", "Cov+Adam\nSTE8", "Cov+SGD\nFP32", "DFA\nMomSign", "Cov+Sign\nFP32", "Cov+Sign\nSTE8"]
        cols = ["#2CA02C", "#FF7F0E", "#1F77B4", "#8C564B", "#D62728", "#9467BD"]
        means = [m1a[k]["final_acc"]["mean"] for k in m_keys]
        stds = [m1a[k]["final_acc"]["std"] for k in m_keys]
        bars = ax.bar(np.arange(len(m_keys)), means, yerr=stds, capsize=3, color=cols, alpha=0.88)
        ax.axhline(54.77, color="#7F7F7F", ls="--", lw=1.3, zorder=2, label="9.11 Non-STE QAT8 (54.8%)")
        ax.axhline(63.81, color="#111111", ls=":", lw=1.3, zorder=2, label="FP32 Cov Ref (63.8%)")
        for b, s in zip(bars, stds):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + s + 1.4,
                f"{b.get_height():.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                zorder=4,
                bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none", alpha=0.8),
            )
        ax.set_xticks(np.arange(len(m_keys)))
        ax.set_xticklabels(m_lbls, fontsize=8.2)
        ax.set_ylim(0, 79)
        ax.set_ylabel("Official Real SHD Test Acc. (%)")
        ax.set_title("A. Real SHD: STE INT8 & Zero-$v_t$ Optimizer Ablation (N=5)")
        ax.grid(True, axis="y", alpha=0.28)
        ax.legend(loc="lower right", fontsize=7.9)

    # Panel B: Track M1b SCFD L=2, L=4 & B=1 Without Adam
    ax = axes[0, 1]
    m1 = payload.get("track_m1_quant_sgd", {})
    if m1:
        b_lbls = [
            "L2\nMom\nDFA", "L2\nMom\nCov", "L2\nPlain\n(0-st)", "L2\nMom+\nSTE8",
            "L4\nMom\nDFA", "L4\nMom\nCov",
            "B=1\nMom\nDFA", "B=1\nMom\nCov", "B=1\nPlain\n(0-st)"
        ]
        l2s = m1["m1b_scfd_l2"]["stats"]
        l4s = m1["m1b_scfd_l4"]["stats"]
        b1s = m1["m1b_scfd_b1_streaming"]["stats"]
        vals = [
            l2s["momsgd_dfa_l2"]["final_acc"], l2s["momsgd_cov_l2"]["final_acc"],
            l2s["plainsgd_cov_l2"]["final_acc"], l2s["momsgd_ste8_cov_l2"]["final_acc"],
            l4s["momsgd_dfa_l4"]["final_acc"], l4s["momsgd_cov_l4"]["final_acc"],
            b1s["momsgd_b1_dfa"]["final_acc"], b1s["momsgd_b1_cov_tonic"]["final_acc"], b1s["plainsgd_b1_cov_tonic"]["final_acc"],
        ]
        cols = ["#2CA02C", "#FF7F0E", "#D62728", "#9467BD", "#2CA02C", "#FF7F0E", "#2CA02C", "#FF7F0E", "#D62728"]
        xp = np.array([0, 1, 2, 3, 4.4, 5.4, 6.8, 7.8, 8.8])
        bars = ax.bar(xp, [v["mean"] for v in vals], yerr=[v["std"] for v in vals], width=0.72, capsize=2.5, color=cols, alpha=0.88)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + v["std"] + 1.1, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.set_xticks(xp)
        ax.set_xticklabels(b_lbls, fontsize=7.6)
        ax.set_ylim(0, 108)
        ax.set_ylabel("20-Class SCFD Test Acc. (%)")
        ax.set_title("B. SCFD Without Adam Moments: MomSGD, PlainSGD & B=1 (N=5)")
        ax.grid(True, axis="y", alpha=0.28)

    # Panel C: Track M2 WM-LIF vs covariant DDR & Corollary 1 Net Positivity
    ax = axes[1, 0]
    m2 = payload.get("track_m2_wm_cor1", {})
    if m2:
        m2a_r = m2["m2a_wm_lif"]["runs"]
        ep_x = np.arange(1, 16)
        styles_m2 = [
            ("dfa_fair", "#2CA02C", "--", "DFA Fair (Fixed B)"),
            ("ddr_v4_cov", "#FF7F0E", "-", "DDR v4-Cov [1-Ph.]"),
            ("wm_lif_norm", "#1F77B4", "-.", "WM-LIF+RowNorm [2-Ph.]"),
            ("wm_lif_unnorm", "#8C564B", ":", "WM-LIF Unnorm [2-Ph.]"),
        ]
        for k, col, ls, lb in styles_m2:
            arr = np.array([r["acc_history"] for r in m2a_r[k]], dtype=np.float64)
            mc, sc = arr.mean(axis=0), arr.std(axis=0, ddof=0)
            rt = np.mean([r["runtime_sec"] for r in m2a_r[k]])
            ax.plot(ep_x, mc, color=col, ls=ls, lw=2.3, label=f"{lb} ({mc[-1]:.1f}%, {rt:.0f}s)")
            ax.fill_between(ep_x, mc - sc, mc + sc, color=col, alpha=0.13)
        # Inset text box summarizing Corollary 1 empirical check
        cor = m2.get("m2b_cor1_audit", {})
        if "real_shd_l2_k20" in cor:
            shd_l1 = cor["real_shd_l2_k20"][0]
            txt = (
                f"Cor.1 SHD L1 (K=20):\n"
                f"CS>0: {100*shd_l1['frac_cs_positive']:.1f}% vs Actual>0: {100*shd_l1['frac_actual_net_positive']:.1f}%\n"
                f"RMS ratio: {shd_l1['rms_compression_ratio']:.3f} (th: {shd_l1['theoretical_inv_sqrt_k']:.3f})"
            )
            ax.text(0.03, 0.96, txt, transform=ax.transAxes, va="top", fontsize=7.6, bbox=dict(boxstyle="round", facecolor="#FFF8EB", alpha=0.9, edgecolor="#CC9944"))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Official Real SHD Test Acc. (%)")
        ax.set_ylim(5, 73)
        ax.set_title("C. Recurrent WM-LIF (2-Phase) vs 1-Phase DDR v4-Cov (N=5)")
        ax.grid(True, alpha=0.28)
        ax.legend(loc="lower right", fontsize=7.6)

    # Panel D: Track M3 Real Neuromorphic N-MNIST Event-Camera Vision
    ax = axes[1, 1]
    m3 = payload.get("track_m3_nmnist", {})
    if m3:
        m3_r = m3["runs"]
        ep_n = np.arange(1, 9)
        styles_m3 = [
            ("dfa_fair", "#2CA02C", "--", "DFA Fair"),
            ("ddr_v4", "#1F77B4", "-.", "DDR v4 (Error-Only)"),
            ("ddr_v4_cov", "#FF7F0E", "-", "DDR v4-Cov [Ours]"),
            ("wt_dfa", "#9467BD", ":", "WT-DFA (Sym. Transport)"),
        ]
        for k, col, ls, lb in styles_m3:
            arr = np.array([r["acc_history"] for r in m3_r[k]], dtype=np.float64)
            mc, sc = arr.mean(axis=0), arr.std(axis=0, ddof=0)
            c1 = np.mean([r["cos_history"][-1][0] for r in m3_r[k]])
            c2 = np.mean([r["cos_history"][-1][1] for r in m3_r[k]])
            ax.plot(ep_n, mc, color=col, ls=ls, lw=2.3, label=f"{lb} ({mc[-1]:.2f}%, cos={c1:+.2f}/{c2:+.2f})")
            ax.fill_between(ep_n, mc - sc, mc + sc, color=col, alpha=0.13)
        p_nm = m3["paired"]["cov_vs_dfa_fair"]["p_value"]
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Official N-MNIST Test Acc. (%)")
        ax.set_xticks(ep_n)
        ax.set_ylim(60, 98.5)
        ax.set_title(f"D. Real Event-Camera N-MNIST (60k/10k, vs DFA p={p_nm:.2e})")
        ax.grid(True, alpha=0.28)
        ax.legend(loc="lower right", fontsize=7.6)

    plt.suptitle("Project 9.12: Edge Precision (STE INT8 & SGD), Recurrent WM-LIF & Cor. 1, and Event-Camera N-MNIST (N=5)", fontsize=11.6, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = out_dir / "hardware_vision_scale.png"
    plt.savefig(fig_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved figure: {fig_path}")
    if PAPER_FIGURES_DIR.exists():
        shutil.copy2(fig_path, PAPER_FIGURES_DIR / "hardware_vision_scale.png")
        print(f"[OK] Synced figure to: {PAPER_FIGURES_DIR / 'hardware_vision_scale.png'}")


def run_track_m2b_cor1_only(seeds: list[int], existing_m2: dict[str, Any] | None) -> dict[str, Any]:
    """Refresh only Corollary 1 signed audit (M2b) and ddr_v4_cov SHD runs without re-running WM baselines."""
    print("\n" + "=" * 78)
    print("TRACK M2b REFRESH: COROLLARY 1 BATCH-CENTERED SIGNED AUDIT (XOR, SCFD, SHD)")
    print("=" * 78)
    t0 = time.time()
    torch.set_num_threads(4)

    X_s_tr, y_s_tr = load_shd_split("train", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    X_s_te, y_s_te = load_shd_split("test", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    cor_shd_eval = X_s_te[:512]
    shd_cov_runs = [
        _train_sequence_run(
            X_s_tr, y_s_tr, X_s_te, y_s_te,
            seed=seed, mode_name="ddr_v4_cov", n_in=140, hidden_dims=(128, 64), n_out=20,
            alpha=0.90, threshold_lr=0.002, feedback_radius=0.35, max_rec_norm=2.5,
            rec_init_scale=0.35, use_leaky_readout=True, decision_start=20,
            batch_size=160, epochs=15, lr=0.009, cosine_eta_min=1e-3, optimizer_type="adam",
            anneal=0.90, gate_steepness=1.2, cor1_eval_x=cor_shd_eval,
            feedback_mode="ddr", adapt_B=True, cov_weight=1.0, oja_decorrelate=True,
            anchor_decay=3e-4, eta_B0=0.35, wm_do_rownorm=True, wm_eval_cor1=True,
        )
        for seed in seeds
    ]
    del X_s_tr, y_s_tr, X_s_te, y_s_te, cor_shd_eval
    gc.collect()

    xor_runs = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        X_x_tr, y_x_tr = generate_temporal_xor(batch_size=640, num_steps=20, seed=seed)
        X_x_te, y_x_te = generate_temporal_xor(batch_size=640, num_steps=20, seed=seed + 10000)
        xor_runs.append(
            _train_sequence_run(
                X_x_tr, y_x_tr, X_x_te, y_x_te,
                seed=seed, mode_name="xor_l4_cov", n_in=5, hidden_dims=(32, 32, 32, 32), n_out=2,
                alpha=0.92, threshold_lr=0.0, feedback_radius=0.10, max_rec_norm=2.5,
                rec_init_scale=0.15, use_leaky_readout=False, decision_start=14,
                batch_size=64, epochs=35, lr=0.008, cosine_eta_min=None, optimizer_type="adam",
                anneal=0.90, eta_B0=0.20, adapt_B=True, feedback_mode="ddr", cov_weight=1.0,
                oja_decorrelate=False, anchor_decay=1e-4, gate_steepness=1.0, use_readout_trace=False,
                wm_eval_cor1=True, cor1_eval_x=X_x_te[:512],
            )
        )

    X_c_tr, y_c_tr = generate_cochlear_shd_digits(n_samples=1600, num_steps=25, n_channels=70, n_classes=20, seed=10, split="train")
    X_c_te, y_c_te = generate_cochlear_shd_digits(n_samples=400, num_steps=25, n_channels=70, n_classes=20, seed=20, split="test")
    scfd_runs = [
        _train_sequence_run(
            X_c_tr, y_c_tr, X_c_te, y_c_te,
            seed=seed, mode_name="scfd_l2_cov", n_in=70, hidden_dims=(128, 64), n_out=20,
            alpha=0.90, threshold_lr=0.0, feedback_radius=0.12, max_rec_norm=2.5,
            rec_init_scale=0.25, use_leaky_readout=True, decision_start=18,
            batch_size=64, epochs=12, lr=0.012, cosine_eta_min=None, optimizer_type="adam",
            anneal=0.85, eta_B0=0.15, adapt_B=True, feedback_mode="ddr", cov_weight=1.0,
            oja_decorrelate=True, anchor_decay=3e-4, gate_steepness=1.1, use_readout_trace=True,
            wm_eval_cor1=True, cor1_eval_x=X_c_te,
        )
        for seed in seeds
    ]

    def _agg_cor1(runs_list: list[dict[str, Any]]) -> list[dict[str, float]]:
        n_layers = len(runs_list[0]["cor1_layers"])
        keys = [
            "n_out", "median_gamma_cs", "frac_cs_positive", "frac_actual_net_positive",
            "rms_c_norm", "rms_u_proj", "rms_compression_ratio", "theoretical_inv_sqrt_k",
            "signed_mean_over_rms_c", "median_signed_total_over_self",
        ]
        out_l = []
        for li in range(n_layers):
            row = {"layer": li + 1}
            for k in keys:
                row[k] = float(np.nanmean([r["cor1_layers"][li][k] for r in runs_list]))
            out_l.append(row)
        return out_l

    cor1_audit = {
        "xor_l4_k2": _agg_cor1(xor_runs),
        "scfd_l2_k20": _agg_cor1(scfd_runs),
        "real_shd_l2_k20": _agg_cor1(shd_cov_runs),
    }
    for task_k, rows_l in cor1_audit.items():
        for row in rows_l:
            print(
                f"  [Cor1 {task_k:<15} L{row['layer']}] K={int(row['n_out']):2d} | "
                f"gamma_CS={row['median_gamma_cs']:.2f} (CS>0: {100*row['frac_cs_positive']:4.1f}%) | "
                f"Actual>0: {100*row['frac_actual_net_positive']:5.1f}% | "
                f"RMS ratio={row['rms_compression_ratio']:.3f} vs 1/sqrt(K)={row['theoretical_inv_sqrt_k']:.3f} | "
                f"mean_sign/RMS={row['signed_mean_over_rms_c']:+.3f}",
                flush=True,
            )

    out_m2 = dict(existing_m2) if existing_m2 is not None else {}
    if "m2a_wm_lif" in out_m2:
        out_m2["m2a_wm_lif"]["runs"]["ddr_v4_cov"] = shd_cov_runs
    out_m2["m2b_cor1_audit"] = cor1_audit
    out_m2["m2b_refresh_elapsed_seconds"] = float(time.time() - t0)
    return out_m2


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 9.12: Hardware Precision, WM-LIF/Cor.1, and Event-Camera N-MNIST")
    parser.add_argument("--track", choices=["all", "m1", "m2", "m2b", "m3", "plot"], default="all")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "results_9_12_hw_vision.json"
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = {"seeds": SEEDS, "ddof": 0}

    if args.plot_only or args.track == "plot":
        render_plot(out_dir, payload)
        return

    def _save() -> None:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[CHECKPOINT] Saved {json_path}", flush=True)

    if args.track in {"all", "m1"}:
        payload["track_m1_quant_sgd"] = run_track_m1_quant_sgd(SEEDS)
        _save()
    if args.track in {"all", "m2"}:
        payload["track_m2_wm_cor1"] = run_track_m2_wm_cor1(SEEDS)
        _save()
    if args.track == "m2b":
        payload["track_m2_wm_cor1"] = run_track_m2b_cor1_only(SEEDS, payload.get("track_m2_wm_cor1"))
        _save()
    if args.track in {"all", "m3"}:
        payload["track_m3_nmnist"] = run_track_m3_nmnist(SEEDS)
        _save()

    render_plot(out_dir, payload)


if __name__ == "__main__":
    main()
