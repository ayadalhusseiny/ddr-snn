"""
Project 9.13: Mechanistic Cadence Isolation, Scaled Oja, and Matched Baselines
==============================================================================
Five-seed paired suite isolating update cadence, Oja scaling, and competitor parity (N=5, ddof=0):
  Track N1: (N1a) Pure step-level EMA flush (`cov_step_flush=True, err_b_weight=0.0`) vs. `hybrid_per_step`
                  vs. `cov_only_batch_end` on Official Real SHD (isolating Eq. 3's net value);
            (N1b) Trace-normalized PSD Oja (`oja_scale_mode="tr_norm": I_K - G/(n_l c^2) >= 0`) vs. `"legacy"`
                  and `no_oja` on wide L=3 Real SHD (256-128-64, 20 ep) and L=4 XOR (20-16-12-10, 40 ep).
  Track N2: (N2a) Matched `Plain-SGD DFA` for literal B=1 SCFD (lr=0.14, threads=1) and `MomSGD DFA` for SHD;
            (N2b) Unbiased fixed-point EMA `WM-LIF Unnorm` (`(1-eta)*B + eta*corr`, no `0.9^51 -> 0` decay bug);
            (N2c) LR-matched `lr=0.009` continuous trace-`DECOLLE` (`t>=20` and `[0,30)`) with generator-matched pairing.
  Track N3: Converged XOR L=4 Corollary 1 audit explicitly logging ep1/peak/final test accuracy alongside Cor. 1 stats.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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
    extract_feedback_tensors,
    generate_cochlear_shd_digits,
    generate_temporal_xor,
    load_nmnist_split,
    load_shd_split,
    paired_significance,
    svd_feedback_diagnostics,
)
from ddr_lab.neurons.lif import SurrogateSpike, lif_step, smooth_nmda_gate

SEEDS = [42, 7, 13, 99, 2024]
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
PAPER_FIG_DIR = REPO_ROOT / "papers" / "paper1_ddr_neurips2026" / "figures"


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


def _summarize_runs(runs_by_mode: dict[str, list[dict[str, Any]]], modes: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in modes:
        recs = runs_by_mode[m]
        cos_f = np.asarray([r["cos_history"][-1] for r in recs], dtype=np.float64)
        dr_f = np.asarray([r["b_drift_rel_history"][-1] for r in recs], dtype=np.float64)
        er_f = np.asarray([r["b_erank_history"][-1] for r in recs], dtype=np.float64)
        item: dict[str, Any] = {
            "ep1_acc": _summarize([r["ep1_acc"] for r in recs]),
            "peak_acc": _summarize([r["peak_acc"] for r in recs]),
            "final_acc": _summarize([r["final_acc"] for r in recs]),
            "cos_final_mean": [float(x) for x in cos_f.mean(axis=0)],
            "cos_final_std": [float(x) for x in cos_f.std(axis=0, ddof=0)],
            "cos_l1": _summarize([r["cos_history"][-1][0] for r in recs]),
            "cos_mean_all_layers": _summarize([float(np.mean(r["cos_history"][-1])) for r in recs]),
            "drift_rel_final_mean": [float(x) for x in dr_f.mean(axis=0)],
            "erank_final_mean": [float(x) for x in er_f.mean(axis=0)],
            "mean_runtime_sec": float(np.mean([r["runtime_sec"] for r in recs])),
        }
        if "sustained" in recs[0]:
            item["sustained_count"] = int(sum(1 for r in recs if r["sustained"]))
            eps = [r["transition_epoch"] for r in recs if r["transition_epoch"] is not None]
            item["mean_transition_epoch"] = float(np.mean(eps)) if eps else None
            item["std_transition_epoch"] = float(np.std(eps, ddof=0)) if eps else None
        out[m] = item
    return out


@torch.no_grad()
def measure_cor1_signed_diagnostics(
    model: DDRv4RecurrentSNN,
    x_eval: torch.Tensor,
    *,
    gate_steepness: float = 1.0,
    cov_beta: float = 0.80,
) -> list[dict[str, float]]:
    """Evaluate exact Theorem 2 + Corollary 1 signed inner-product diagnostics per layer."""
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
        b_hat = F.normalize(Bs[idx].detach(), dim=1)
        w_hat = F.normalize(w_t, dim=1)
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


def _run_ddr_sequence(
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
    optimizer_type: str = "adam",
    eta_B0: float = 0.35,
    anneal: float = 0.90,
    adapt_B: bool = True,
    feedback_mode: str = "ddr",
    cov_weight: float = 1.0,
    err_b_weight: float = 1.0,
    oja_decorrelate: bool = True,
    oja_scale_mode: str = "legacy",
    anchor_decay: float = 3e-4,
    gate_steepness: float = 1.2,
    use_readout_trace: bool = True,
    cov_centering_mode: str = "batch",
    feedback_update_cadence: str = "per_step",
    cov_step_flush: bool = False,
    wm_probe_sigma: float = 0.30,
    wm_eta0: float = 0.08,
    track_xor_95: bool = False,
    eval_cor1: bool = False,
) -> dict[str, Any]:
    """Run one deterministic seed under unified DDR / DFA / unbiased WM-LIF."""
    _seed_everything(seed)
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
    diag_mode = "ddr" if feedback_mode == "wm_lif_ema" else ("dfa" if feedback_mode == "dfa" else "ddr")
    ref_bs = extract_feedback_tensors(model, mode=diag_mode)

    if optimizer_type == "adam":
        opt: torch.optim.Optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer_type == "momsgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif optimizer_type == "plainsgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0)
    else:
        raise ValueError(f"Unsupported optimizer_type: {optimizer_type!r}")

    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=cosine_eta_min)
        if cosine_eta_min is not None
        else None
    )
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True, generator=gen)

    is_wm_lif = feedback_mode == "wm_lif_ema"
    train_fb_mode = "dfa" if is_wm_lif else feedback_mode
    thrs = model._get_buffer_list("thr")
    Bs = model._get_buffer_list("B")

    acc_hist: list[float] = []
    cos_hist: list[list[float]] = []
    drift_hist: list[list[float]] = []
    erank_hist: list[list[float]] = []
    first_95: int | None = None

    for ep in range(1, epochs + 1):
        eta_ep = eta_B0 * (anneal ** (ep - 1)) if adapt_B else 0.0
        ewm_ep = wm_eta0 * (0.90 ** (ep - 1))
        for xb, yb in loader:
            model.local_train_step(
                xb,
                yb,
                opt,
                decision_start=decision_start,
                eta_B=(0.0 if is_wm_lif else eta_ep),
                beta=0.85,
                beta_ap=0.92,
                adapt_B=(False if is_wm_lif else adapt_B),
                gate_mode="v4",
                oja_decorrelate=(False if is_wm_lif else oja_decorrelate),
                oja_scale_mode=oja_scale_mode,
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
                tonic_beta=0.96,
                feedback_update_cadence=feedback_update_cadence,
                cov_norm_mode="mean_row",
                cov_step_flush=cov_step_flush,
            )

            if is_wm_lif:
                # Phase 2 Unbiased Unnormalized EMA Weight Mirroring across recurrent LIF layers (no 0.9^51 decay to zero)
                with torch.no_grad():
                    probe_x = xb[: min(64, int(xb.shape[0]))]
                    bsz_p, steps_p, _ = probe_x.shape
                    v0 = [torch.zeros(bsz_p, h) for h in model.hidden_dims]
                    z0 = [torch.zeros(bsz_p, h) for h in model.hidden_dims]
                    v_hist: list[list[torch.Tensor]] = [[] for _ in range(model.depth)]
                    z_hist: list[list[torch.Tensor]] = [[] for _ in range(model.depth)]
                    y_base_sum = torch.zeros(bsz_p, n_out)
                    for t in range(steps_p):
                        inp = probe_x[:, t, :]
                        for l_idx in range(model.depth):
                            cur = inp @ model.w_ff[l_idx].t() + z0[l_idx] @ model.w_rec[l_idx].t()
                            v0[l_idx], z0[l_idx] = lif_step(v0[l_idx], z0[l_idx], cur, model.alpha, thrs[l_idx])
                            v_hist[l_idx].append(v0[l_idx])
                            z_hist[l_idx].append(z0[l_idx])
                            inp = z0[l_idx]
                        if t >= decision_start:
                            y_base_sum += z0[-1] @ model.w_out.t()
                    y_base = y_base_sum / float(max(1, steps_p - decision_start))
                    pre_idx = max(0, decision_start - 1)
                    for l_idx in range(model.depth):
                        xi = torch.randn(bsz_p, model.hidden_dims[l_idx]) * wm_probe_sigma
                        vp = [v_hist[k][pre_idx].clone() for k in range(model.depth)]
                        zp = [z_hist[k][pre_idx].clone() for k in range(model.depth)]
                        y_pert_sum = torch.zeros(bsz_p, n_out)
                        for t in range(decision_start, steps_p):
                            src = z_hist[l_idx - 1][t] if l_idx > 0 else probe_x[:, t, :]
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
                        # Convex unbiased EMA preserves signal magnitude without collapsing B -> 0 or exploding
                        b_new = (1.0 - ewm_ep) * Bs[l_idx].data + ewm_ep * corr
                        Bs[l_idx].data.copy_(b_new)

        if sched is not None:
            sched.step()

        acc = float(model.evaluate(X_te, y_te, decision_start=decision_start) * 100.0)
        acc_hist.append(acc)
        if track_xor_95 and first_95 is None and acc >= 95.0:
            first_95 = ep
        cos_hist.append([float(x) for x in model.get_alignment_cosines()])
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
        "runtime_sec": float(time.time() - t0),
    }
    if track_xor_95:
        rec["transition_epoch"] = first_95
        rec["sustained"] = bool(acc_hist[-1] >= 95.0)
    if eval_cor1:
        rec["cor1_layers"] = measure_cor1_signed_diagnostics(model, X_te[: min(512, int(X_te.shape[0]))], gate_steepness=gate_steepness)

    del model, opt, sched, loader
    gc.collect()
    return rec


def _run_decolle_traces_shd(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    *,
    seed: int,
    mode_name: str,
    dec20_only: bool,
    lr: float = 0.009,
    epochs: int = 15,
) -> dict[str, Any]:
    """Run continuous P/Q-trace DECOLLE at matched lr=0.009 on Official Real SHD."""
    _seed_everything(seed)
    t0 = time.time()
    model = DDRv4RecurrentSNN(
        n_in=140,
        hidden_dims=(128, 64),
        n_out=20,
        alpha=0.90,
        threshold_lr=0.002,
        feedback_radius=0.35,
        max_rec_norm=2.5,
        use_leaky_readout=True,
        rec_init_scale=0.35,
        seed=seed,
    )
    ref_bs = extract_feedback_tensors(model, mode="dfa")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-3)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=160, shuffle=True, generator=gen)
    aux_heads = [torch.randn(20, h) / np.sqrt(h) for h in model.hidden_dims]
    thrs = model._get_buffer_list("thr")

    acc_hist: list[float] = []
    cos_hist: list[list[float]] = []
    drift_hist: list[list[float]] = []
    erank_hist: list[list[float]] = []

    for _ep in range(1, epochs + 1):
        for xb, yb in loader:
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
                aux_div = float(dec_len) if dec20_only else float(steps)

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
                        if (not dec20_only) or (t >= 20):
                            e_aux = (torch.softmax(v_aux[idx], dim=1) - one_hot) / aux_div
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
        sched.step()
        acc_hist.append(float(model.evaluate(X_te, y_te, decision_start=20) * 100.0))
        cos_hist.append([0.0 for _ in range(model.depth)])
        diag = svd_feedback_diagnostics(model, mode="dfa", ref_bs=ref_bs)
        drift_hist.append([float(v) for v in diag["drift_rel"]])
        erank_hist.append([float(v) for v in diag["erank"]])

    rec = {
        "seed": seed,
        "mode": mode_name,
        "ep1_acc": float(acc_hist[0]),
        "peak_acc": float(max(acc_hist)),
        "final_acc": float(acc_hist[-1]),
        "acc_history": acc_hist,
        "cos_history": cos_hist,
        "b_drift_rel_history": drift_hist,
        "b_erank_history": erank_hist,
        "runtime_sec": float(time.time() - t0),
    }
    del model, opt, sched, loader
    gc.collect()
    return rec


def run_track_n1_mechanisms(seeds: list[int]) -> dict[str, Any]:
    """Track N1: (N1a) Eq. 3 vs step-flush momentum decay on SHD; (N1b) PSD Oja tr_norm on K2 SHD & XOR."""
    print("\n" + "=" * 78)
    print("TRACK N1: EQ. (3) VS. STEP-FLUSH ISOLATION + PSD TRACE-NORMALIZED OJA")
    print("=" * 78)
    t0 = time.time()
    torch.set_num_threads(4)

    X_s_tr, y_s_tr = load_shd_split("train", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    X_s_te, y_s_te = load_shd_split("test", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)

    # N1a: Real SHD L=2 (128-64, 15 ep, generator=gen) isolating pure step-level EMA/anchor flush vs. Eq. (3)
    n1a_specs = [
        ("cov_only_batch_end", dict(err_b_weight=0.0, feedback_update_cadence="batch_end", cov_step_flush=False)),
        ("cov_only_step_flush", dict(err_b_weight=0.0, feedback_update_cadence="per_step", cov_step_flush=True)),
        ("hybrid_per_step", dict(err_b_weight=1.0, feedback_update_cadence="per_step", cov_step_flush=False)),
    ]
    n1a_runs: dict[str, list[dict[str, Any]]] = {n: [] for n, _ in n1a_specs}
    for name, kw in n1a_specs:
        for seed in seeds:
            rec = _run_ddr_sequence(
                X_s_tr, y_s_tr, X_s_te, y_s_te,
                seed=seed, mode_name=name, n_in=140, hidden_dims=(128, 64), n_out=20,
                alpha=0.90, threshold_lr=0.002, feedback_radius=0.35, max_rec_norm=2.5,
                rec_init_scale=0.35, use_leaky_readout=True, decision_start=20,
                batch_size=160, epochs=15, lr=0.009, cosine_eta_min=1e-3,
                optimizer_type="adam", eta_B0=0.35, anneal=0.90, oja_decorrelate=True,
                oja_scale_mode="legacy", anchor_decay=3e-4, gate_steepness=1.2,
                use_readout_trace=True, **kw,
            )
            n1a_runs[name].append(rec)
        fin = [r["final_acc"] for r in n1a_runs[name]]
        print(f"  [N1a SHD Flush] {name:<21} | fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}%", flush=True)

    n1a_out = {
        "runs": n1a_runs,
        "stats": _summarize_runs(n1a_runs, [n for n, _ in n1a_specs]),
        "paired": {
            "hybrid_vs_step_flush": _paired_summary(
                [r["final_acc"] for r in n1a_runs["hybrid_per_step"]],
                [r["final_acc"] for r in n1a_runs["cov_only_step_flush"]],
            ),
            "step_flush_vs_batch_end": _paired_summary(
                [r["final_acc"] for r in n1a_runs["cov_only_step_flush"]],
                [r["final_acc"] for r in n1a_runs["cov_only_batch_end"]],
            ),
            "hybrid_vs_batch_end": _paired_summary(
                [r["final_acc"] for r in n1a_runs["hybrid_per_step"]],
                [r["final_acc"] for r in n1a_runs["cov_only_batch_end"]],
            ),
        },
    }

    # N1b (Part 1): K2 Wide Deep Real SHD L=3 (256-128-64, 20 ep, Tr(G_L1)=31.36 > K=20)
    k2_specs = [
        ("k2_oja_legacy", dict(oja_decorrelate=True, oja_scale_mode="legacy")),
        ("k2_oja_tr_norm", dict(oja_decorrelate=True, oja_scale_mode="tr_norm")),
        ("k2_no_oja", dict(oja_decorrelate=False, oja_scale_mode="legacy")),
    ]
    k2_runs: dict[str, list[dict[str, Any]]] = {n: [] for n, _ in k2_specs}
    for name, kw in k2_specs:
        for seed in seeds:
            rec = _run_ddr_sequence(
                X_s_tr, y_s_tr, X_s_te, y_s_te,
                seed=seed, mode_name=name, n_in=140, hidden_dims=(256, 128, 64), n_out=20,
                alpha=0.90, threshold_lr=0.002, feedback_radius=0.35, max_rec_norm=2.5,
                rec_init_scale=0.35, use_leaky_readout=True, decision_start=20,
                batch_size=160, epochs=20, lr=0.009, cosine_eta_min=1e-3,
                optimizer_type="adam", eta_B0=0.35, anneal=0.92, err_b_weight=1.0,
                anchor_decay=3e-4, gate_steepness=1.2, use_readout_trace=True, **kw,
            )
            k2_runs[name].append(rec)
        fin = [r["final_acc"] for r in k2_runs[name]]
        c1 = [r["cos_history"][-1][0] for r in k2_runs[name]]
        print(f"  [N1b K2 SHD L=3] {name:<17} | fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}% cos_L1={np.mean(c1):+.3f}", flush=True)

    k2_out = {
        "runs": k2_runs,
        "stats": _summarize_runs(k2_runs, [n for n, _ in k2_specs]),
        "paired": {
            "tr_norm_vs_legacy_acc": _paired_summary(
                [r["final_acc"] for r in k2_runs["k2_oja_tr_norm"]],
                [r["final_acc"] for r in k2_runs["k2_oja_legacy"]],
            ),
            "tr_norm_vs_legacy_cos_l1": _paired_summary(
                [r["cos_history"][-1][0] for r in k2_runs["k2_oja_tr_norm"]],
                [r["cos_history"][-1][0] for r in k2_runs["k2_oja_legacy"]],
            ),
            "no_oja_vs_legacy_cos_l1": _paired_summary(
                [r["cos_history"][-1][0] for r in k2_runs["k2_no_oja"]],
                [r["cos_history"][-1][0] for r in k2_runs["k2_oja_legacy"]],
            ),
        },
    }
    del X_s_tr, y_s_tr, X_s_te, y_s_te
    gc.collect()

    # N1b (Part 2): XOR L=4 (20-16-12-10, 40 ep, matched 9.11 I3, Tr(G_L1)=3.2 > K=2)
    xor_specs = [
        ("xor_oja_legacy", dict(oja_decorrelate=True, oja_scale_mode="legacy")),
        ("xor_oja_tr_norm", dict(oja_decorrelate=True, oja_scale_mode="tr_norm")),
        ("xor_no_oja", dict(oja_decorrelate=False, oja_scale_mode="legacy")),
    ]
    xor_runs: dict[str, list[dict[str, Any]]] = {n: [] for n, _ in xor_specs}
    for name, kw in xor_specs:
        for seed in seeds:
            _seed_everything(seed)
            X_x_tr, y_x_tr = generate_temporal_xor(batch_size=640, num_steps=20, seed=seed)
            X_x_te, y_x_te = generate_temporal_xor(batch_size=640, num_steps=20, seed=seed + 10000)
            rec = _run_ddr_sequence(
                X_x_tr, y_x_tr, X_x_te, y_x_te,
                seed=seed, mode_name=name, n_in=5, hidden_dims=(20, 16, 12, 10), n_out=2,
                alpha=0.92, threshold_lr=0.005, feedback_radius=0.40, max_rec_norm=2.5,
                rec_init_scale=0.50, use_leaky_readout=False, decision_start=14,
                batch_size=64, epochs=40, lr=0.03, cosine_eta_min=None,
                optimizer_type="adam", eta_B0=0.15, anneal=0.90, err_b_weight=1.0,
                anchor_decay=3e-4, gate_steepness=1.2, use_readout_trace=False,
                track_xor_95=True, **kw,
            )
            xor_runs[name].append(rec)
        fin = [r["final_acc"] for r in xor_runs[name]]
        c_m = [float(np.mean(r["cos_history"][-1])) for r in xor_runs[name]]
        print(f"  [N1b XOR L=4   ] {name:<17} | fin={np.mean(fin):5.2f}% mean_cos={np.mean(c_m):+.3f}", flush=True)

    xor_out = {
        "runs": xor_runs,
        "stats": _summarize_runs(xor_runs, [n for n, _ in xor_specs]),
        "paired": {
            "tr_norm_vs_legacy_cos": _paired_summary(
                [float(np.mean(r["cos_history"][-1])) for r in xor_runs["xor_oja_tr_norm"]],
                [float(np.mean(r["cos_history"][-1])) for r in xor_runs["xor_oja_legacy"]],
            ),
            "no_oja_vs_legacy_cos": _paired_summary(
                [float(np.mean(r["cos_history"][-1])) for r in xor_runs["xor_no_oja"]],
                [float(np.mean(r["cos_history"][-1])) for r in xor_runs["xor_oja_legacy"]],
            ),
        },
    }

    elapsed = float(time.time() - t0)
    print(f"Track N1 finished in {elapsed:.1f}s")
    return {"elapsed_seconds": elapsed, "n1a_eq2_vs_flush": n1a_out, "n1b_k2_shd_oja": k2_out, "n1b_xor_l4_oja": xor_out}


def run_track_n2_baselines(seeds: list[int], n1_payload: dict[str, Any] | None, ref_912: dict[str, Any] | None) -> dict[str, Any]:
    """Track N2: Matched Plain-SGD B=1 DFA, MomSGD SHD DFA, Unbiased WM-LIF Unnorm, and lr=0.009 DECOLLE."""
    print("\n" + "=" * 78)
    print("TRACK N2: FAIR OPTIMIZER / UNBIASED WM-LIF / LR-MATCHED DECOLLE BASELINES")
    print("=" * 78)
    t0 = time.time()

    # N2a-1: Matched B=1 SCFD Plain-SGD DFA (lr=0.14 -> 0.02, threads=1, 4 ep)
    X_c_tr, y_c_tr = generate_cochlear_shd_digits(n_samples=1600, num_steps=25, n_channels=70, n_classes=20, seed=10, split="train")
    X_c_te, y_c_te = generate_cochlear_shd_digits(n_samples=400, num_steps=25, n_channels=70, n_classes=20, seed=20, split="test")

    torch.set_num_threads(1)
    b1_dfa_runs: list[dict[str, Any]] = []
    for seed in seeds:
        rec = _run_ddr_sequence(
            X_c_tr, y_c_tr, X_c_te, y_c_te,
            seed=seed, mode_name="scfd_b1_plainsgd_dfa", n_in=70, hidden_dims=(128, 64), n_out=20,
            alpha=0.90, threshold_lr=0.0, feedback_radius=0.12, max_rec_norm=2.5,
            rec_init_scale=0.25, use_leaky_readout=True, decision_start=18,
            batch_size=1, epochs=4, lr=0.14, cosine_eta_min=0.02, optimizer_type="plainsgd",
            eta_B0=0.0, anneal=0.80, adapt_B=False, feedback_mode="dfa", cov_weight=0.0,
            err_b_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, gate_steepness=1.1,
            use_readout_trace=True, cov_centering_mode="batch",
        )
        b1_dfa_runs.append(rec)
    torch.set_num_threads(4)
    print(
        f"  [N2a SCFD B=1 ] plainsgd_b1_dfa   | ep1={np.mean([r['ep1_acc'] for r in b1_dfa_runs]):5.2f}% fin={np.mean([r['final_acc'] for r in b1_dfa_runs]):5.2f}%+/-{np.std([r['final_acc'] for r in b1_dfa_runs], ddof=0):4.2f}%",
        flush=True,
    )
    n2a_b1_out: dict[str, Any] = {
        "runs": {"plainsgd_b1_dfa": b1_dfa_runs},
        "stats": _summarize_runs({"plainsgd_b1_dfa": b1_dfa_runs}, ["plainsgd_b1_dfa"]),
        "paired": {},
    }
    if ref_912 is not None:
        cov_b1_runs = ref_912["track_m1_quant_sgd"]["m1b_scfd_b1_streaming"]["runs"]["plainsgd_b1_cov_tonic"]
        n2a_b1_out["paired"]["cov_vs_matched_plainsgd_dfa_fin"] = _paired_summary(
            [r["final_acc"] for r in cov_b1_runs],
            [r["final_acc"] for r in b1_dfa_runs],
        )
        n2a_b1_out["paired"]["cov_vs_matched_plainsgd_dfa_ep1"] = _paired_summary(
            [r["ep1_acc"] for r in cov_b1_runs],
            [r["ep1_acc"] for r in b1_dfa_runs],
        )
    del X_c_tr, y_c_tr, X_c_te, y_c_te
    gc.collect()

    # Load SHD once for N2a-2, N2b, N2c
    X_s_tr, y_s_tr = load_shd_split("train", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    X_s_te, y_s_te = load_shd_split("test", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)

    # N2a-2: Matched MomSGD DFA on Real SHD (lr=0.14 -> 0.015)
    shd_momsgd_dfa_runs: list[dict[str, Any]] = []
    for seed in seeds:
        rec = _run_ddr_sequence(
            X_s_tr, y_s_tr, X_s_te, y_s_te,
            seed=seed, mode_name="shd_momsgd_fp32_dfa", n_in=140, hidden_dims=(128, 64), n_out=20,
            alpha=0.90, threshold_lr=0.002, feedback_radius=0.35, max_rec_norm=2.5,
            rec_init_scale=0.35, use_leaky_readout=True, decision_start=20,
            batch_size=160, epochs=15, lr=0.14, cosine_eta_min=0.015, optimizer_type="momsgd",
            eta_B0=0.0, anneal=0.90, adapt_B=False, feedback_mode="dfa", cov_weight=0.0,
            err_b_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, gate_steepness=1.2,
            use_readout_trace=True,
        )
        shd_momsgd_dfa_runs.append(rec)
    print(
        f"  [N2a SHD MomSGD] momsgd_fp32_dfa   | fin={np.mean([r['final_acc'] for r in shd_momsgd_dfa_runs]):5.2f}%+/-{np.std([r['final_acc'] for r in shd_momsgd_dfa_runs], ddof=0):4.2f}%",
        flush=True,
    )
    n2a_shd_out: dict[str, Any] = {
        "runs": {"shd_momsgd_fp32_dfa": shd_momsgd_dfa_runs},
        "stats": _summarize_runs({"shd_momsgd_fp32_dfa": shd_momsgd_dfa_runs}, ["shd_momsgd_fp32_dfa"]),
        "paired": {},
    }
    if ref_912 is not None:
        momsgd_cov_runs = ref_912["track_m1_quant_sgd"]["m1a_real_shd"]["runs"]["momsgd_fp32_cov"]
        n2a_shd_out["paired"]["cov_vs_matched_momsgd_dfa"] = _paired_summary(
            [r["final_acc"] for r in momsgd_cov_runs],
            [r["final_acc"] for r in shd_momsgd_dfa_runs],
        )

    # N2b: Unbiased EMA WM-LIF Unnorm on Real SHD (15 ep)
    wm_unnorm_fixed_runs: list[dict[str, Any]] = []
    for seed in seeds:
        rec = _run_ddr_sequence(
            X_s_tr, y_s_tr, X_s_te, y_s_te,
            seed=seed, mode_name="wm_lif_unnorm_ema", n_in=140, hidden_dims=(128, 64), n_out=20,
            alpha=0.90, threshold_lr=0.002, feedback_radius=0.35, max_rec_norm=2.5,
            rec_init_scale=0.35, use_leaky_readout=True, decision_start=20,
            batch_size=160, epochs=15, lr=0.009, cosine_eta_min=1e-3, optimizer_type="adam",
            eta_B0=0.0, anneal=0.90, adapt_B=False, feedback_mode="wm_lif_ema", cov_weight=0.0,
            err_b_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, gate_steepness=1.2,
            use_readout_trace=True, wm_probe_sigma=0.30, wm_eta0=0.08,
        )
        wm_unnorm_fixed_runs.append(rec)
    print(
        f"  [N2b WM Fixed  ] wm_lif_unnorm_ema | fin={np.mean([r['final_acc'] for r in wm_unnorm_fixed_runs]):5.2f}%+/-{np.std([r['final_acc'] for r in wm_unnorm_fixed_runs], ddof=0):4.2f}% cos={np.round(np.mean([r['cos_history'][-1] for r in wm_unnorm_fixed_runs], axis=0), 3).tolist()}",
        flush=True,
    )
    n2b_out: dict[str, Any] = {
        "runs": {"wm_lif_unnorm_ema": wm_unnorm_fixed_runs},
        "stats": _summarize_runs({"wm_lif_unnorm_ema": wm_unnorm_fixed_runs}, ["wm_lif_unnorm_ema"]),
        "paired": {},
    }
    if ref_912 is not None:
        m2a = ref_912["track_m2_wm_cor1"]["m2a_wm_lif"]["runs"]
        n2b_out["paired"]["cov_vs_wm_unnorm_ema"] = _paired_summary(
            [r["final_acc"] for r in m2a["ddr_v4_cov"]],
            [r["final_acc"] for r in wm_unnorm_fixed_runs],
        )
        n2b_out["paired"]["wm_norm_vs_wm_unnorm_ema"] = _paired_summary(
            [r["final_acc"] for r in m2a["wm_lif_norm"]],
            [r["final_acc"] for r in wm_unnorm_fixed_runs],
        )

    # N2c: Fair-LR (lr=0.009) Trace-DECOLLE on Real SHD
    dec_runs: dict[str, list[dict[str, Any]]] = {"decolle_traces_dec20_lr009": [], "decolle_traces_full_lr009": []}
    for name, d20 in [("decolle_traces_dec20_lr009", True), ("decolle_traces_full_lr009", False)]:
        for seed in seeds:
            rec = _run_decolle_traces_shd(X_s_tr, y_s_tr, X_s_te, y_s_te, seed=seed, mode_name=name, dec20_only=d20, lr=0.009, epochs=15)
            dec_runs[name].append(rec)
        fin = [r["final_acc"] for r in dec_runs[name]]
        print(f"  [N2c DECOLLE   ] {name:<25} | fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}%", flush=True)

    paired_dec: dict[str, Any] = {}
    cov_gen_runs = (
        n1_payload["n1a_eq2_vs_flush"]["runs"]["hybrid_per_step"]
        if n1_payload is not None
        else (ref_912["track_m2_wm_cor1"]["m2a_wm_lif"]["runs"]["ddr_v4_cov"] if ref_912 else None)
    )
    if cov_gen_runs is not None:
        cov_fin = [r["final_acc"] for r in cov_gen_runs]
        paired_dec["cov_gen_vs_dec20_lr009"] = _paired_summary(cov_fin, [r["final_acc"] for r in dec_runs["decolle_traces_dec20_lr009"]])
        paired_dec["cov_gen_vs_full_lr009"] = _paired_summary(cov_fin, [r["final_acc"] for r in dec_runs["decolle_traces_full_lr009"]])

    n2c_out = {
        "runs": dec_runs,
        "stats": _summarize_runs(dec_runs, ["decolle_traces_dec20_lr009", "decolle_traces_full_lr009"]),
        "paired": paired_dec,
    }
    del X_s_tr, y_s_tr, X_s_te, y_s_te
    gc.collect()

    elapsed = float(time.time() - t0)
    print(f"Track N2 finished in {elapsed:.1f}s")
    return {
        "elapsed_seconds": elapsed,
        "n2a_scfd_b1_plainsgd_dfa": n2a_b1_out,
        "n2a_shd_momsgd_dfa": n2a_shd_out,
        "n2b_wm_lif_unnorm_ema": n2b_out,
        "n2c_decolle_lr009": n2c_out,
    }


def run_track_n3_cor1_xor(seeds: list[int]) -> dict[str, Any]:
    """Track N3: Convergent XOR L=4 Corollary 1 audit explicitly logging convergence accuracy alongside Cor. 1 stats."""
    print("\n" + "=" * 78)
    print("TRACK N3: CONVERGENT XOR L=4 COROLLARY 1 AUDIT WITH FULL ACCURACY LOGGING")
    print("=" * 78)
    t0 = time.time()
    torch.set_num_threads(4)

    specs = [
        ("xor_m2b_32x4", dict(hidden_dims=(32, 32, 32, 32), epochs=35, lr=0.008, c=0.10, rec=0.15, thr=0.0, eta_B0=0.20, oja=False, lam=1e-4, k=1.0, leaky=False, rtr=False)),
        ("xor_std_20_16_12_10", dict(hidden_dims=(20, 16, 12, 10), epochs=40, lr=0.03, c=0.40, rec=0.50, thr=0.005, eta_B0=0.15, oja=False, lam=3e-4, k=1.2, leaky=False, rtr=False)),
    ]
    runs_out: dict[str, list[dict[str, Any]]] = {n: [] for n, _ in specs}
    cor1_agg: dict[str, list[dict[str, float]]] = {}

    for name, cfg in specs:
        for seed in seeds:
            _seed_everything(seed)
            X_x_tr, y_x_tr = generate_temporal_xor(batch_size=640, num_steps=20, seed=seed)
            X_x_te, y_x_te = generate_temporal_xor(batch_size=640, num_steps=20, seed=seed + 10000)
            rec = _run_ddr_sequence(
                X_x_tr, y_x_tr, X_x_te, y_x_te,
                seed=seed, mode_name=name, n_in=5, hidden_dims=cfg["hidden_dims"], n_out=2,
                alpha=0.92, threshold_lr=cfg["thr"], feedback_radius=cfg["c"], max_rec_norm=2.5,
                rec_init_scale=cfg["rec"], use_leaky_readout=cfg["leaky"], decision_start=14,
                batch_size=64, epochs=cfg["epochs"], lr=cfg["lr"], cosine_eta_min=None,
                optimizer_type="adam", eta_B0=cfg["eta_B0"], anneal=0.90, err_b_weight=1.0,
                oja_decorrelate=cfg["oja"], anchor_decay=cfg["lam"], gate_steepness=cfg["k"],
                use_readout_trace=cfg["rtr"], track_xor_95=True, eval_cor1=True,
            )
            runs_out[name].append(rec)

        fin = [r["final_acc"] for r in runs_out[name]]
        sust = sum(1 for r in runs_out[name] if r["sustained"])
        n_layers = len(runs_out[name][0]["cor1_layers"])
        agg_rows = []
        for li in range(n_layers):
            keys = [k for k in runs_out[name][0]["cor1_layers"][li] if k not in {"layer", "n_out", "n_active"}]
            row = {"layer": li + 1, "n_out": runs_out[name][0]["cor1_layers"][li]["n_out"]}
            for k in keys:
                row[k] = float(np.nanmean([r["cor1_layers"][li][k] for r in runs_out[name]]))
            agg_rows.append(row)
        cor1_agg[name] = agg_rows
        print(
            f"  [N3 XOR Cor.1] {name:<20} | sust={sust}/5 fin={np.mean(fin):6.2f}%+/-{np.std(fin, ddof=0):4.2f}% | L1 Act>0={100*agg_rows[0]['frac_actual_net_positive']:5.1f}% (CS={100*agg_rows[0]['frac_cs_positive']:4.1f}%)",
            flush=True,
        )

    elapsed = float(time.time() - t0)
    print(f"Track N3 finished in {elapsed:.1f}s")
    return {
        "elapsed_seconds": elapsed,
        "runs": runs_out,
        "stats": _summarize_runs(runs_out, [n for n, _ in specs]),
        "cor1_audit": cor1_agg,
    }


def render_plot(out_dir: Path, payload: dict[str, Any], ref_912: dict[str, Any] | None) -> None:
    """Render clean 2x2 Figure 15 synthesizing Tracks N1 & N2."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))

    # Panel A: N1a Eq. (3) vs Step-Flush Momentum Isolation on SHD
    if "track_n1" in payload:
        n1a = payload["track_n1"]["n1a_eq2_vs_flush"]["stats"]
        ax = axes[0, 0]
        labels = ["Cov-Only\n(batch_end)", "Cov+StepFlush\n(err=0, per_step)", "Hybrid Eq.(3)+Cov\n(full, per_step)"]
        keys = ["cov_only_batch_end", "cov_only_step_flush", "hybrid_per_step"]
        means = [n1a[k]["final_acc"]["mean"] for k in keys]
        stds = [n1a[k]["final_acc"]["std"] for k in keys]
        colors = ["#607d8b", "#0288d1", "#e65100"]
        bars = ax.bar(range(3), means, yerr=stds, capsize=4, color=colors, alpha=0.88, width=0.55)
        for b, m, s in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2, m + s + 0.55, f"{m:.2f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
        p_flush = payload["track_n1"]["n1a_eq2_vs_flush"]["paired"]["hybrid_vs_step_flush"]["p_value"]
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels, fontsize=8.7)
        ax.set_ylim(45, 70.5)
        ax.set_ylabel("Official Real SHD Final Acc. (%)")
        ax.set_title(f"A. Isolating Eq. (3) vs. Step-Flush Cadence (p={p_flush:.3f})", fontsize=10.2, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

        # Panel B: N1b K2 SHD L=3 Wide Oja Legacy vs tr_norm vs No-Oja (Final Acc & L1 Cosine)
        ax = axes[0, 1]
        k2 = payload["track_n1"]["n1b_k2_shd_oja"]["stats"]
        k_keys = ["k2_oja_legacy", "k2_oja_tr_norm", "k2_no_oja"]
        k_labels = ["Oja Legacy\n(Tr(G)=31.4>20)", "Oja tr_norm\n(I - G/Tr(G)>=0)", "No Oja"]
        acc_m = [k2[k]["final_acc"]["mean"] for k in k_keys]
        acc_s = [k2[k]["final_acc"]["std"] for k in k_keys]
        c1_m = [k2[k]["cos_l1"]["mean"] * 100.0 for k in k_keys]
        x = np.arange(3)
        w = 0.34
        b1 = ax.bar(x - w / 2, acc_m, yerr=acc_s, width=w, capsize=3.5, color="#1976d2", alpha=0.88, label="Final Acc (%)")
        b2 = ax.bar(x + w / 2, c1_m, width=w, color="#2e7d32", alpha=0.88, label="L1 cos x100")
        for b, m, s in zip(b1, acc_m, acc_s):
            ax.text(b.get_x() + b.get_width() / 2, m + s + 1.1, f"{m:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        for b, m in zip(b2, c1_m):
            ax.text(b.get_x() + b.get_width() / 2, max(m, 0) + 1.2, f"{m/100:+.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.axhline(19.5, ls="--", color="#555555", lw=1.1, label="DFA Fair L1 cos (+0.195)")
        ax.set_xticks(x)
        ax.set_xticklabels(k_labels, fontsize=8.6)
        ax.set_ylim(0, 78)
        ax.set_ylabel("Acc (%) / L1 Cos (x100)")
        ax.set_title("B. Wide L=3 SHD (256-128-64): Oja tr_norm Fixes L1 Sign Flip", fontsize=10.2, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.0)
        ax.grid(True, axis="y", alpha=0.3)

    # Panel C: N2a & N2b Fair Optimizer / WM-LIF Controls
    if "track_n2" in payload:
        ax = axes[1, 0]
        n2 = payload["track_n2"]
        dfa_b1_m = n2["n2a_scfd_b1_plainsgd_dfa"]["stats"]["plainsgd_b1_dfa"]["final_acc"]["mean"]
        dfa_b1_s = n2["n2a_scfd_b1_plainsgd_dfa"]["stats"]["plainsgd_b1_dfa"]["final_acc"]["std"]
        cov_b1_m = ref_912["track_m1_quant_sgd"]["m1b_scfd_b1_streaming"]["stats"]["plainsgd_b1_cov_tonic"]["final_acc"]["mean"] if ref_912 else 93.90
        cov_b1_s = ref_912["track_m1_quant_sgd"]["m1b_scfd_b1_streaming"]["stats"]["plainsgd_b1_cov_tonic"]["final_acc"]["std"] if ref_912 else 0.70
        dfa_mom_m = n2["n2a_shd_momsgd_dfa"]["stats"]["shd_momsgd_fp32_dfa"]["final_acc"]["mean"]
        dfa_mom_s = n2["n2a_shd_momsgd_dfa"]["stats"]["shd_momsgd_fp32_dfa"]["final_acc"]["std"]
        cov_mom_m = ref_912["track_m1_quant_sgd"]["m1a_real_shd"]["stats"]["momsgd_fp32_cov"]["final_acc"]["mean"] if ref_912 else 42.08
        cov_mom_s = ref_912["track_m1_quant_sgd"]["m1a_real_shd"]["stats"]["momsgd_fp32_cov"]["final_acc"]["std"] if ref_912 else 1.22

        lbls = ["B=1 SCFD\nPlain-SGD\nDFA", "B=1 SCFD\nPlain-SGD\nCov (tonic)", "SHD\nMomSGD\nDFA", "SHD\nMomSGD\nCov"]
        vals = [dfa_b1_m, cov_b1_m, dfa_mom_m, cov_mom_m]
        errs = [dfa_b1_s, cov_b1_s, dfa_mom_s, cov_mom_s]
        cols = ["#388e3c", "#e65100", "#388e3c", "#e65100"]
        bars = ax.bar(range(4), vals, yerr=errs, capsize=3.5, color=cols, alpha=0.88, width=0.55)
        for b, m, s in zip(bars, vals, errs):
            ax.text(b.get_x() + b.get_width() / 2, m + s + 1.6, f"{m:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.set_xticks(range(4))
        ax.set_xticklabels(lbls, fontsize=8.4)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Final Test Acc. (%)")
        ax.set_title("C. Matched Plain-SGD B=1 DFA & SHD MomSGD DFA Controls", fontsize=10.2, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

        # Panel D: N2b & N2c Fair SHD Competitors (WM-LIF Unnorm Fixed & DECOLLE lr=0.009)
        ax = axes[1, 1]
        wm_em = n2["n2b_wm_lif_unnorm_ema"]["stats"]["wm_lif_unnorm_ema"]["final_acc"]
        dec = n2["n2c_decolle_lr009"]["stats"]
        cov_m = payload["track_n1"]["n1a_eq2_vs_flush"]["stats"]["hybrid_per_step"]["final_acc"] if "track_n1" in payload else {"mean": 63.81, "std": 1.66}
        wm_nm = ref_912["track_m2_wm_cor1"]["m2a_wm_lif"]["stats"]["wm_lif_norm"]["final_acc"] if ref_912 else {"mean": 63.96, "std": 2.36}

        d_lbls = ["DDR v4-Cov\n(1-phase)", "WM-LIF+Norm\n(2-phase)", "WM-LIF Unnorm\n(Fixed EMA)", "DECOLLE dec20\n(lr=0.009)", "DECOLLE [0,30)\n(lr=0.009)"]
        d_vals = [cov_m["mean"], wm_nm["mean"], wm_em["mean"], dec["decolle_traces_dec20_lr009"]["final_acc"]["mean"], dec["decolle_traces_full_lr009"]["final_acc"]["mean"]]
        d_errs = [cov_m["std"], wm_nm["std"], wm_em["std"], dec["decolle_traces_dec20_lr009"]["final_acc"]["std"], dec["decolle_traces_full_lr009"]["final_acc"]["std"]]
        d_cols = ["#e65100", "#1976d2", "#4fc3f7", "#7b1fa2", "#4a148c"]
        bars = ax.bar(range(5), d_vals, yerr=d_errs, capsize=3.5, color=d_cols, alpha=0.88, width=0.58)
        for b, m, s in zip(bars, d_vals, d_errs):
            ax.text(b.get_x() + b.get_width() / 2, m + s + 0.65, f"{m:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(range(5))
        ax.set_xticklabels(d_lbls, fontsize=8.0)
        ax.set_ylim(45, 76)
        ax.set_ylabel("Official Real SHD Final Acc. (%)")
        ax.set_title("D. Fair SHD Competitors: Unbiased WM-LIF & lr=0.009 DECOLLE", fontsize=10.2, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

    plt.suptitle("Project 9.13: Mechanistic Controls, Trace-Normalized Oja, and Fair Baseline Audits (N=5)", fontsize=12.4, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    local_png = SCRIPT_DIR / "audit_controls_scale.png"
    plt.savefig(local_png, dpi=240, bbox_inches="tight")
    print(f"[OK] Saved figure: {local_png}")
    if PAPER_FIG_DIR.exists():
        paper_png = PAPER_FIG_DIR / "audit_controls_scale.png"
        plt.savefig(paper_png, dpi=240, bbox_inches="tight")
        print(f"[OK] Synced figure to: {paper_png}")
    plt.close(fig)


def run_track_n1b_gram_iso(seeds: list[int], existing_n1: dict[str, Any] | None) -> dict[str, Any]:
    """Track N1b addendum: evaluate PSD isotropic-scaled Oja (`gram_iso`: I_K - K*G/(n_l c^2)) on L=3 SHD & L=4 XOR."""
    print("\n" + "=" * 78)
    print("TRACK N1b ADDENDUM: ISOTROPIC PSD OJA (gram_iso) ON WIDE L=3 SHD & L=4 XOR")
    print("=" * 78)
    t0 = time.time()
    torch.set_num_threads(4)

    X_s_tr, y_s_tr = load_shd_split("train", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    X_s_te, y_s_te = load_shd_split("test", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    shd_gram_runs: list[dict[str, Any]] = []
    for seed in seeds:
        rec = _run_ddr_sequence(
            X_s_tr, y_s_tr, X_s_te, y_s_te,
            seed=seed, mode_name="k2_oja_gram_iso", n_in=140, hidden_dims=(256, 128, 64), n_out=20,
            alpha=0.90, threshold_lr=0.002, feedback_radius=0.35, max_rec_norm=2.5,
            rec_init_scale=0.35, use_leaky_readout=True, decision_start=20,
            batch_size=160, epochs=20, lr=0.009, cosine_eta_min=1e-3,
            optimizer_type="adam", eta_B0=0.35, anneal=0.92, err_b_weight=1.0,
            oja_decorrelate=True, oja_scale_mode="gram_iso", anchor_decay=3e-4,
            gate_steepness=1.2, use_readout_trace=True,
        )
        shd_gram_runs.append(rec)
    fin_s = [r["final_acc"] for r in shd_gram_runs]
    c1_s = [r["cos_history"][-1][0] for r in shd_gram_runs]
    print(f"  [N1b SHD gram_iso] fin={np.mean(fin_s):5.2f}%+/-{np.std(fin_s, ddof=0):4.2f}% cos_L1={np.mean(c1_s):+.3f}", flush=True)
    del X_s_tr, y_s_tr, X_s_te, y_s_te
    gc.collect()

    xor_gram_runs: list[dict[str, Any]] = []
    for seed in seeds:
        _seed_everything(seed)
        X_x_tr, y_x_tr = generate_temporal_xor(batch_size=640, num_steps=20, seed=seed)
        X_x_te, y_x_te = generate_temporal_xor(batch_size=640, num_steps=20, seed=seed + 10000)
        rec = _run_ddr_sequence(
            X_x_tr, y_x_tr, X_x_te, y_x_te,
            seed=seed, mode_name="xor_oja_gram_iso", n_in=5, hidden_dims=(20, 16, 12, 10), n_out=2,
            alpha=0.92, threshold_lr=0.005, feedback_radius=0.40, max_rec_norm=2.5,
            rec_init_scale=0.50, use_leaky_readout=False, decision_start=14,
            batch_size=64, epochs=40, lr=0.03, cosine_eta_min=None,
            optimizer_type="adam", eta_B0=0.15, anneal=0.90, err_b_weight=1.0,
            oja_decorrelate=True, oja_scale_mode="gram_iso", anchor_decay=3e-4,
            gate_steepness=1.2, use_readout_trace=False, track_xor_95=True,
        )
        xor_gram_runs.append(rec)
    fin_x = [r["final_acc"] for r in xor_gram_runs]
    c_x = [float(np.mean(r["cos_history"][-1])) for r in xor_gram_runs]
    print(f"  [N1b XOR gram_iso] fin={np.mean(fin_x):5.2f}% mean_cos={np.mean(c_x):+.3f}", flush=True)

    out_n1 = dict(existing_n1) if existing_n1 is not None else {}
    if "n1b_k2_shd_oja" in out_n1:
        k2 = out_n1["n1b_k2_shd_oja"]
        k2["runs"]["k2_oja_gram_iso"] = shd_gram_runs
        k2["stats"]["k2_oja_gram_iso"] = _summarize_runs({"k2_oja_gram_iso": shd_gram_runs}, ["k2_oja_gram_iso"])["k2_oja_gram_iso"]
        k2["paired"]["gram_iso_vs_legacy_acc"] = _paired_summary(fin_s, [r["final_acc"] for r in k2["runs"]["k2_oja_legacy"]])
        k2["paired"]["gram_iso_vs_legacy_cos_l1"] = _paired_summary(c1_s, [r["cos_history"][-1][0] for r in k2["runs"]["k2_oja_legacy"]])
        k2["paired"]["gram_iso_vs_tr_norm_acc"] = _paired_summary(fin_s, [r["final_acc"] for r in k2["runs"]["k2_oja_tr_norm"]])
    if "n1b_xor_l4_oja" in out_n1:
        xo = out_n1["n1b_xor_l4_oja"]
        xo["runs"]["xor_oja_gram_iso"] = xor_gram_runs
        xo["stats"]["xor_oja_gram_iso"] = _summarize_runs({"xor_oja_gram_iso": xor_gram_runs}, ["xor_oja_gram_iso"])["xor_oja_gram_iso"]
        xo["paired"]["gram_iso_vs_legacy_cos"] = _paired_summary(c_x, [float(np.mean(r["cos_history"][-1])) for r in xo["runs"]["xor_oja_legacy"]])
    out_n1["n1b_gram_elapsed_seconds"] = float(time.time() - t0)
    return out_n1


def run_track_n4_nmnist_controls(seeds: list[int]) -> dict[str, Any]:
    """Track N4: Controlled 6k/2k N-MNIST comparison against BPTT, trace-DECOLLE, WT-DFA, and binary spikes."""
    print("\n" + "=" * 78)
    print("TRACK N4: N-MNIST 6k/2k BASELINE CONTROLS (BPTT, TRACE-DECOLLE, BINARY SPIKES)")
    print("=" * 78)
    t0 = time.time()
    torch.set_num_threads(4)

    X_nm_tr, y_nm_tr = load_nmnist_split("train", num_steps=20, spatial_pool=2, count_mode="log1p", max_samples=6000)
    X_nm_te, y_nm_te = load_nmnist_split("test", num_steps=20, spatial_pool=2, count_mode="log1p", max_samples=2000)
    X_bin_tr = (X_nm_tr > 0.0).float()
    X_bin_te = (X_nm_te > 0.0).float()

    runs_out: dict[str, list[dict[str, Any]]] = {
        k: [] for k in ("dfa_fair", "ddr_v4_cov", "ddr_v4_cov_binary", "wt_dfa", "decolle_traces", "bptt")
    }

    # Standard local / WT methods via _run_ddr_sequence
    seq_specs = [
        ("dfa_fair", X_nm_tr, X_nm_te, dict(adapt_B=False, feedback_mode="dfa", cov_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, eta_B0=0.0)),
        ("ddr_v4_cov", X_nm_tr, X_nm_te, dict(adapt_B=True, feedback_mode="ddr", cov_weight=1.0, oja_decorrelate=True, anchor_decay=3e-4, eta_B0=0.22)),
        ("ddr_v4_cov_binary", X_bin_tr, X_bin_te, dict(adapt_B=True, feedback_mode="ddr", cov_weight=1.0, oja_decorrelate=True, anchor_decay=3e-4, eta_B0=0.22)),
        ("wt_dfa", X_nm_tr, X_nm_te, dict(adapt_B=False, feedback_mode="symmetric", cov_weight=0.0, oja_decorrelate=False, anchor_decay=0.0, eta_B0=0.0)),
    ]
    for mode, xtr, xte, kw in seq_specs:
        for seed in seeds:
            rec = _run_ddr_sequence(
                xtr, y_nm_tr, xte, y_nm_te,
                seed=seed, mode_name=mode, n_in=578, hidden_dims=(128, 64), n_out=10,
                alpha=0.90, threshold_lr=0.001, feedback_radius=0.20, max_rec_norm=2.5,
                rec_init_scale=0.30, use_leaky_readout=True, decision_start=14,
                batch_size=384, epochs=8, lr=0.009, cosine_eta_min=1e-3,
                optimizer_type="adam", anneal=0.88, gate_steepness=1.1,
                use_readout_trace=True, **kw,
            )
            runs_out[mode].append(rec)
        fin = [r["final_acc"] for r in runs_out[mode]]
        print(f"  [N4 N-MNIST 6k] {mode:<18} | fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}%", flush=True)

    # Trace-DECOLLE (t >= 0 auxiliary traces, lr=0.009) on N-MNIST 6k/2k
    for seed in seeds:
        _seed_everything(seed)
        ts = time.time()
        model = DDRv4RecurrentSNN(
            n_in=578, hidden_dims=(128, 64), n_out=10, alpha=0.90, threshold_lr=0.001,
            feedback_radius=0.20, max_rec_norm=2.5, use_leaky_readout=True, rec_init_scale=0.30, seed=seed,
        )
        ref_bs = extract_feedback_tensors(model, mode="dfa")
        opt = torch.optim.Adam(model.parameters(), lr=0.009)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8, eta_min=1e-3)
        gen = torch.Generator().manual_seed(seed)
        loader = DataLoader(TensorDataset(X_nm_tr, y_nm_tr), batch_size=384, shuffle=True, generator=gen)
        aux_heads = [torch.randn(10, h) / np.sqrt(h) for h in model.hidden_dims]
        thrs = model._get_buffer_list("thr")
        acc_hist: list[float] = []
        cos_hist: list[list[float]] = []
        drift_hist: list[list[float]] = []
        erank_hist: list[list[float]] = []
        for _ep in range(1, 9):
            for xb, yb in loader:
                bsz, steps, _ = xb.shape
                with torch.no_grad():
                    v = [torch.zeros(bsz, h) for h in model.hidden_dims]
                    z = [torch.zeros(bsz, h) for h in model.hidden_dims]
                    v_aux = [torch.zeros(bsz, 10) for _ in model.hidden_dims]
                    v_out = torch.zeros(bsz, 10)
                    in_dims = [model.n_in, *model.hidden_dims[:-1]]
                    e_ff = [torch.zeros(bsz, d) for d in in_dims]
                    e_rec = [torch.zeros(bsz, h) for h in model.hidden_dims]
                    e_out_tr = torch.zeros(bsz, model.hidden_dims[-1])
                    g_ff = [torch.zeros_like(w) for w in model.w_ff]
                    g_rec = [torch.zeros_like(w) for w in model.w_rec]
                    g_out = torch.zeros_like(model.w_out)
                    sc_tot = [torch.zeros(h) for h in model.hidden_dims]
                    one_hot = torch.zeros(bsz, 10)
                    one_hot.scatter_(1, yb.unsqueeze(1), 1.0)
                    dec_len = max(1, steps - 14)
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
                            v[idx], z[idx] = v_new, zn
                            sc_tot[idx] += zn.mean(dim=0)
                            v_aux[idx] = model.alpha * v_aux[idx] + zn @ aux_heads[idx].t()
                            e_aux = (torch.softmax(v_aux[idx], dim=1) - one_hot) / float(steps)
                            local_sig = (e_aux @ aux_heads[idx]) * sg
                            g_ff[idx] += (local_sig.t() @ e_ff[idx]) / bsz
                            g_rec[idx] += (local_sig.t() @ e_rec[idx]) / bsz
                            inp = zn
                        e_out_tr = model.alpha * e_out_tr + z[-1]
                        v_out = model.alpha * v_out + z[-1] @ model.w_out.t()
                        if t >= 14:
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
            sched.step()
            acc_hist.append(float(model.evaluate(X_nm_te, y_nm_te, decision_start=14) * 100.0))
            cos_hist.append([0.0 for _ in range(model.depth)])
            diag = svd_feedback_diagnostics(model, mode="dfa", ref_bs=ref_bs)
            drift_hist.append([float(v) for v in diag["drift_rel"]])
            erank_hist.append([float(v) for v in diag["erank"]])
        runs_out["decolle_traces"].append({
            "seed": seed, "mode": "decolle_traces", "ep1_acc": float(acc_hist[0]),
            "peak_acc": float(max(acc_hist)), "final_acc": float(acc_hist[-1]),
            "acc_history": acc_hist, "cos_history": cos_hist,
            "b_drift_rel_history": drift_hist, "b_erank_history": erank_hist,
            "runtime_sec": float(time.time() - ts),
        })
        del model, opt, sched, loader
        gc.collect()
    fin_d = [r["final_acc"] for r in runs_out["decolle_traces"]]
    print(f"  [N4 N-MNIST 6k] decolle_traces     | fin={np.mean(fin_d):5.2f}%+/-{np.std(fin_d, ddof=0):4.2f}%", flush=True)

    # Surrogate BPTT on N-MNIST 6k/2k (threshold_lr=0.001 matched)
    for seed in seeds:
        _seed_everything(seed)
        ts = time.time()
        model = DDRv4RecurrentSNN(
            n_in=578, hidden_dims=(128, 64), n_out=10, alpha=0.90, threshold_lr=0.001,
            feedback_radius=0.20, max_rec_norm=2.5, use_leaky_readout=True, rec_init_scale=0.30, seed=seed,
        )
        ref_bs = extract_feedback_tensors(model, mode="dfa")
        opt = torch.optim.Adam(model.parameters(), lr=0.009)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8, eta_min=1e-3)
        gen = torch.Generator().manual_seed(seed)
        loader = DataLoader(TensorDataset(X_nm_tr, y_nm_tr), batch_size=384, shuffle=True, generator=gen)
        acc_hist = []
        cos_hist = []
        drift_hist = []
        erank_hist = []
        for _ep in range(1, 9):
            for xb, yb in loader:
                opt.zero_grad()
                out, rates = model(xb, differentiable=True, return_spike_rates=True)
                loss = F.cross_entropy(out[:, 14:, :].mean(dim=1), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                model.enforce_recurrent_bound()
                model.apply_threshold_homeostasis(rates)
            sched.step()
            acc_hist.append(float(model.evaluate(X_nm_te, y_nm_te, decision_start=14) * 100.0))
            cos_hist.append([0.0 for _ in range(model.depth)])
            diag = svd_feedback_diagnostics(model, mode="dfa", ref_bs=ref_bs)
            drift_hist.append([float(v) for v in diag["drift_rel"]])
            erank_hist.append([float(v) for v in diag["erank"]])
        runs_out["bptt"].append({
            "seed": seed, "mode": "bptt", "ep1_acc": float(acc_hist[0]),
            "peak_acc": float(max(acc_hist)), "final_acc": float(acc_hist[-1]),
            "acc_history": acc_hist, "cos_history": cos_hist,
            "b_drift_rel_history": drift_hist, "b_erank_history": erank_hist,
            "runtime_sec": float(time.time() - ts),
        })
        del model, opt, sched, loader
        gc.collect()
    fin_b = [r["final_acc"] for r in runs_out["bptt"]]
    print(f"  [N4 N-MNIST 6k] bptt               | fin={np.mean(fin_b):5.2f}%+/-{np.std(fin_b, ddof=0):4.2f}%", flush=True)

    del X_nm_tr, y_nm_tr, X_nm_te, y_nm_te, X_bin_tr, X_bin_te
    gc.collect()
    order = ["dfa_fair", "ddr_v4_cov", "ddr_v4_cov_binary", "wt_dfa", "decolle_traces", "bptt"]
    stats_out = _summarize_runs(runs_out, order)
    cov_fin = [r["final_acc"] for r in runs_out["ddr_v4_cov"]]
    paired_out = {
        f"cov_vs_{m}": _paired_summary(cov_fin, [r["final_acc"] for r in runs_out[m]])
        for m in ("dfa_fair", "ddr_v4_cov_binary", "wt_dfa", "decolle_traces", "bptt")
    }
    paired_out["binary_vs_dfa_fair"] = _paired_summary(
        [r["final_acc"] for r in runs_out["ddr_v4_cov_binary"]],
        [r["final_acc"] for r in runs_out["dfa_fair"]],
    )
    elapsed = float(time.time() - t0)
    print(f"Track N4 finished in {elapsed:.1f}s")
    return {"elapsed_seconds": elapsed, "runs": runs_out, "stats": stats_out, "paired": paired_out}


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 9.13: Mechanistic Isolation, PSD Oja, & Fair Baselines")
    parser.add_argument("--track", choices=["all", "n1", "n1b_gram", "n2", "n3", "n4", "plot"], default="all")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    json_path = SCRIPT_DIR / "results_9_13_audit.json"
    p912_path = SCRIPT_DIR.parent / "project_9_12_hardware_vision" / "results_9_12_hw_vision.json"
    ref_912 = json.loads(p912_path.read_text(encoding="utf-8")) if p912_path.exists() else None
    payload: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {"seeds": SEEDS, "ddof": 0}

    if args.plot_only or args.track == "plot":
        render_plot(SCRIPT_DIR, payload, ref_912)
        return

    if args.track in {"all", "n1"}:
        payload["track_n1"] = run_track_n1_mechanisms(SEEDS)
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[CHECKPOINT] Saved Track N1 to {json_path}")

    if args.track in {"all", "n1b_gram"}:
        payload["track_n1"] = run_track_n1b_gram_iso(SEEDS, payload.get("track_n1"))
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[CHECKPOINT] Saved Track N1b gram_iso to {json_path}")

    if args.track in {"all", "n2"}:
        payload["track_n2"] = run_track_n2_baselines(SEEDS, payload.get("track_n1"), ref_912)
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[CHECKPOINT] Saved Track N2 to {json_path}")

    if args.track in {"all", "n3"}:
        payload["track_n3"] = run_track_n3_cor1_xor(SEEDS)
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[CHECKPOINT] Saved Track N3 to {json_path}")

    if args.track in {"all", "n4"}:
        payload["track_n4_nmnist"] = run_track_n4_nmnist_controls(SEEDS)
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[CHECKPOINT] Saved Track N4 to {json_path}")

    payload["total_elapsed_seconds"] = float(
        sum(payload[k]["elapsed_seconds"] for k in ("track_n1", "track_n2", "track_n3", "track_n4_nmnist") if k in payload)
    )
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved complete Project 9.13 results: {json_path} ({payload['total_elapsed_seconds']:.1f}s)")
    render_plot(SCRIPT_DIR, payload, ref_912)


if __name__ == "__main__":
    main()
