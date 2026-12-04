"""
Alignment geometry, depth power-law fitting, and statistical significance metrics.
"""

from typing import Sequence

import numpy as np
from scipy import stats
import torch


def alignment_cosine(B: torch.Tensor, W_downstream: torch.Tensor) -> float:
    """
    Compute Frobenius cosine similarity between feedback matrix B and W^T (or upstream-downstream projection).
    """
    b_vec = B.reshape(-1).detach().cpu()
    w_vec = W_downstream.t().reshape(-1).detach().cpu()
    if b_vec.numel() != w_vec.numel():
        raise ValueError(
            f"Incompatible tensor sizes for alignment: {B.shape} vs {W_downstream.t().shape}"
        )
    denom = b_vec.norm() * w_vec.norm()
    if denom < 1e-12:
        return 0.0
    return float(torch.dot(b_vec, w_vec) / denom)


def fit_depth_power_law(
    depths: Sequence[int | float],
    transition_epochs: Sequence[float],
) -> tuple[float, float]:
    """
    Fit T(L) = T0 * L^alpha in log-log space and return (alpha, T0).
    """
    log_L = np.log(np.asarray(depths, dtype=float))
    log_T = np.log(np.asarray(transition_epochs, dtype=float))
    slope, intercept = np.polyfit(log_L, log_T, 1)
    return float(slope), float(np.exp(intercept))


def paired_significance(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> tuple[float, float]:
    """Compute paired two-tailed t-test statistic and p-value."""
    t_stat, p_val = stats.ttest_rel(scores_a, scores_b)
    return float(t_stat), float(p_val)


_SYMMETRIC_MODES = frozenset({"sym_eprop", "symmetric", "bptt"})


@torch.no_grad()
def extract_feedback_tensors(model: torch.nn.Module, mode: str = "ddr") -> list[torch.Tensor]:
    """Return detached copies of active feedback matrices (W_eff^T for symmetric modes, B_l otherwise)."""
    depth = int(model.depth)
    if mode in _SYMMETRIC_MODES:
        active_bs: list[torch.Tensor | None] = [None] * depth
        w_eff = model.w_out.detach()
        for idx in range(depth - 1, -1, -1):
            active_bs[idx] = w_eff.t().clone()
            if idx > 0:
                w_eff = w_eff @ model.w_ff[idx].detach()
        return [b for b in active_bs if b is not None]
    return [getattr(model, f"B_{idx}").detach().clone() for idx in range(depth)]


@torch.no_grad()
def svd_feedback_diagnostics(
    model: torch.nn.Module,
    mode: str = "ddr",
    ref_bs: Sequence[torch.Tensor] | None = None,
) -> dict[str, list[float]]:
    """Measure layerwise feedback displacement ||B - B_ref||_F, entropy effective rank, and condition ratio."""
    depth = int(model.depth)
    active_bs = extract_feedback_tensors(model, mode=mode)
    if ref_bs is None:
        if mode in _SYMMETRIC_MODES:
            raise ValueError(
                f"mode='{mode}' requires explicit baseline `ref_bs` captured at init "
                "via `extract_feedback_tensors(model, mode)`; comparing W_eff^T against unused B0 is invalid."
            )
        baseline_bs = [getattr(model, f"B0_{idx}").detach() for idx in range(depth)]
    else:
        if len(ref_bs) != depth:
            raise ValueError(f"Expected {depth} reference tensors, got {len(ref_bs)}.")
        baseline_bs = [t.detach() for t in ref_bs]

    drift_frob: list[float] = []
    drift_rel: list[float] = []
    erank: list[float] = []
    cond: list[float] = []
    for idx in range(depth):
        b_mat = active_bs[idx]
        b0_mat = baseline_bs[idx]
        diff_norm = float((b_mat - b0_mat).norm().item())
        b0_norm = float(b0_mat.norm().item())
        drift_frob.append(diff_norm)
        drift_rel.append(diff_norm / max(b0_norm, 1e-12))

        s = torch.linalg.svdvals(b_mat)
        s_sum = float(s.sum().item())
        if s_sum > 1e-12:
            p = s / s_sum
            p_pos = p[p > 1e-12]
            erank.append(float(torch.exp(-(p_pos * torch.log(p_pos)).sum()).item()))
        else:
            erank.append(0.0)
        cond.append(float((s[0] / (s[-1] + 1e-12)).item()))

    return {
        "drift_frob": drift_frob,
        "drift_rel": drift_rel,
        "erank": erank,
        "cond": cond,
    }
