"""
Project 9.7: Active Feedback-Plasticity & Oja Sweep (Temporal MNIST & Real SHD)
================================================================================
Systematically evaluates the active feedback-plasticity regime (eta_B x lambda_a
x oja_decorrelate) against matched fixed-feedback DFA Fair across 5 paired seeds:

Part A (Temporal Spiking MNIST, L=3, T=16, 8 epochs):
  - Matched static baseline: DFA Fair (eta_B=0, adapt_B=False, gate_mode="v4")
  - 3 x 3 active Oja grid: eta_B0 in {0.01, 0.05, 0.10} x lambda_a in {0.0, 3e-4, 1e-3}
  - High-drift boundary stress point: eta_B0=0.50, lambda_a=0.0 (oja=True)
  Logs full SVD feedback diagnostics (drift_rel, erank, cond), layer alignment,
  and late-epoch collapse statistics (ep7 - ep8, including seed=2024).

Part B (Official ZenkeLab Real SHD, L=2, T=30, 15 epochs):
  Identical protocol to Project 9.6 (`torch.set_num_threads(4)`) adding full
  SVD feedback diagnostics across:
  - DFA Fair (adapt_B=False)
  - 2 x 2 DDR v4 factorial at eta_B0=0.15: oja in {False, True} x lambda_a in {3e-4, 0.0}
  - Active Oja high-rate check: oja=True, eta_B0=0.50, lambda_a=0.0
"""

import argparse
import gc
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from ddr_lab import (
    DDRv4RecurrentSNN,
    encode_progressive_temporal_mnist,
    extract_feedback_tensors,
    get_mnist_loaders,
    load_shd_split,
    paired_significance,
    svd_feedback_diagnostics,
)

SEEDS = [42, 7, 13, 99, 2024]

MNIST_EPOCHS = 8
MNIST_STEPS = 16
MNIST_DEC_START = 11
MNIST_TRAIN_SAMPLES = 3200
MNIST_TEST_SAMPLES = 2000
MNIST_BATCH_SIZE = 64
MNIST_HIDDEN = (128, 96, 64)
MNIST_ETA_GRID = [0.01, 0.05, 0.10]
MNIST_LAM_GRID = [0.0, 3e-4, 1e-3]

SHD_EPOCHS = 15
SHD_STEPS = 30
SHD_CHANNELS = 140
SHD_DEC_START = 20
SHD_HIDDEN = (128, 64)
SHD_BATCH_SIZE = 160


def _fmt_float_tag(val: float) -> str:
    """Format hyperparameter float cleanly for JSON/condition keys."""
    if val == 0.0:
        return "0"
    if val >= 0.01:
        return f"{val:g}"
    return f"{val:.0e}".replace("e-0", "e-")


def _safe_paired_sig(scores_a: list[float], scores_b: list[float]) -> dict[str, float]:
    """Compute paired two-sided t-test cleanly, guarding identical zero-diff inputs."""
    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    diff = arr_a - arr_b
    diff_mean = float(np.mean(diff))
    if np.allclose(diff, 0.0, atol=1e-12):
        return {"diff_mean": 0.0, "t_stat": 0.0, "p_value": 1.0}
    t_stat, p_val = paired_significance(scores_a, scores_b)
    if np.isnan(t_stat) or np.isnan(p_val):
        return {"diff_mean": diff_mean, "t_stat": 0.0, "p_value": 1.0}
    return {"diff_mean": diff_mean, "t_stat": float(t_stat), "p_value": float(p_val)}


def run_mnist_seed(
    cfg: dict,
    seed: int,
    train_loader: DataLoader,
    test_batches: list[tuple[torch.Tensor, torch.Tensor]],
) -> dict:
    """Train and evaluate one Part A Temporal MNIST condition/seed pair."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DDRv4RecurrentSNN(
        n_in=196,
        hidden_dims=MNIST_HIDDEN,
        n_out=10,
        alpha=0.90,
        threshold_lr=0.0,
        feedback_radius=0.12,
        max_rec_norm=2.5,
        use_leaky_readout=True,
        rec_init_scale=0.25,
        seed=seed,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.010)

    adapt_b = bool(cfg["adapt_B"])
    eta_b0 = float(cfg["eta_B0"])
    lam = float(cfg["lambda_a"])
    oja = bool(cfg["oja_decorrelate"])
    fb_mode = "ddr" if adapt_b else "dfa"

    ref_bs = extract_feedback_tensors(model, mode=fb_mode)
    init_diag = svd_feedback_diagnostics(model, mode=fb_mode, ref_bs=ref_bs)

    test_acc_history: list[float] = []
    cos_l1_history: list[float] = []
    cos_l2_history: list[float] = []
    cos_l3_history: list[float] = []
    b_drift_frob_history: list[list[float]] = []
    b_drift_rel_history: list[list[float]] = []
    b_erank_history: list[list[float]] = []
    b_cond_history: list[list[float]] = []

    for epoch in range(1, MNIST_EPOCHS + 1):
        eta_ep = eta_b0 * (0.75 ** (epoch - 1)) if adapt_b else 0.0
        for imgs, targets in train_loader:
            spikes = encode_progressive_temporal_mnist(imgs, num_steps=MNIST_STEPS)
            model.local_train_step(
                spikes,
                targets,
                optimizer,
                decision_start=MNIST_DEC_START,
                eta_B=eta_ep,
                beta=0.85,
                beta_ap=0.92,
                adapt_B=adapt_b,
                gate_mode="v4",
                oja_decorrelate=oja if adapt_b else False,
                anchor_decay=lam if adapt_b else 0.0,
                epsi_decay=0.0,
                depth_scale_lr=True,
                use_readout_trace=False,
                feedback_mode=fb_mode,
            )

        correct_total = 0.0
        sample_total = 0
        with torch.no_grad():
            for spikes_te, targets_te in test_batches:
                bs = int(targets_te.shape[0])
                correct_total += model.evaluate(spikes_te, targets_te, decision_start=MNIST_DEC_START) * bs
                sample_total += bs
        test_acc_history.append(float((correct_total / max(1, sample_total)) * 100.0))

        cos_vals = model.get_alignment_cosines()
        cos_l1_history.append(float(cos_vals[0]))
        cos_l2_history.append(float(cos_vals[1]))
        cos_l3_history.append(float(cos_vals[2]))

        diag = svd_feedback_diagnostics(model, mode=fb_mode, ref_bs=ref_bs)
        b_drift_frob_history.append(diag["drift_frob"])
        b_drift_rel_history.append(diag["drift_rel"])
        b_erank_history.append(diag["erank"])
        b_cond_history.append(diag["cond"])

    del model, optimizer
    gc.collect()

    ep7_acc = float(test_acc_history[-2])
    final_acc = float(test_acc_history[-1])
    peak_acc = float(max(test_acc_history))
    return {
        "seed": seed,
        "key": cfg["key"],
        "ep7_acc": ep7_acc,
        "final_acc": final_acc,
        "peak_acc": peak_acc,
        "late_drop_ep7_to_ep8": float(ep7_acc - final_acc),
        "peak_to_final_drop": float(peak_acc - final_acc),
        "test_acc_history": test_acc_history,
        "cos_l1_history": cos_l1_history,
        "cos_l2_history": cos_l2_history,
        "cos_l3_history": cos_l3_history,
        "init_diagnostics": init_diag,
        "b_drift_frob_history": b_drift_frob_history,
        "b_drift_rel_history": b_drift_rel_history,
        "b_erank_history": b_erank_history,
        "b_cond_history": b_cond_history,
    }


def run_shd_seed(
    cfg: dict,
    seed: int,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
) -> dict:
    """Train and evaluate one Part B Real SHD condition/seed pair (Project 9.6 protocol)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DDRv4RecurrentSNN(
        n_in=SHD_CHANNELS,
        hidden_dims=SHD_HIDDEN,
        n_out=20,
        alpha=0.90,
        threshold_lr=0.002,
        feedback_radius=0.35,
        max_rec_norm=2.5,
        use_leaky_readout=True,
        rec_init_scale=0.35,
        seed=seed,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.009)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=SHD_EPOCHS, eta_min=1e-3
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(X_tr, y_tr),
        batch_size=SHD_BATCH_SIZE,
        shuffle=True,
        generator=gen,
    )

    adapt_b = bool(cfg["adapt_B"])
    eta_b0 = float(cfg["eta_B0"])
    lam = float(cfg["lambda_a"])
    oja = bool(cfg["oja_decorrelate"])
    fb_mode = "ddr" if adapt_b else "dfa"

    ref_bs = extract_feedback_tensors(model, mode=fb_mode)
    init_diag = svd_feedback_diagnostics(model, mode=fb_mode, ref_bs=ref_bs)

    acc_history: list[float] = []
    cos_l1_history: list[float] = []
    cos_l2_history: list[float] = []
    b_drift_frob_history: list[list[float]] = []
    b_drift_rel_history: list[list[float]] = []
    b_erank_history: list[list[float]] = []
    b_cond_history: list[list[float]] = []

    for epoch in range(1, SHD_EPOCHS + 1):
        eta_ep = eta_b0 * (0.90 ** (epoch - 1)) if adapt_b else 0.0
        for xb, yb in train_loader:
            model.local_train_step(
                xb,
                yb,
                optimizer,
                decision_start=SHD_DEC_START,
                eta_B=eta_ep,
                beta=0.85,
                beta_ap=0.92,
                adapt_B=adapt_b,
                gate_mode="v4",
                oja_decorrelate=oja if adapt_b else False,
                anchor_decay=lam if adapt_b else 0.0,
                use_readout_trace=True,
                depth_scale_lr=True,
                gate_steepness=1.2,
                feedback_mode=fb_mode,
            )
        scheduler.step()
        acc = model.evaluate(X_te, y_te, decision_start=SHD_DEC_START) * 100.0
        acc_history.append(float(acc))

        cos_vals = model.get_alignment_cosines()
        cos_l1_history.append(float(cos_vals[0]))
        cos_l2_history.append(float(cos_vals[1]))

        diag = svd_feedback_diagnostics(model, mode=fb_mode, ref_bs=ref_bs)
        b_drift_frob_history.append(diag["drift_frob"])
        b_drift_rel_history.append(diag["drift_rel"])
        b_erank_history.append(diag["erank"])
        b_cond_history.append(diag["cond"])

    del model, optimizer, scheduler, train_loader
    gc.collect()

    return {
        "seed": seed,
        "key": cfg["key"],
        "ep4_acc": float(acc_history[3]),
        "ep8_acc": float(acc_history[7]),
        "ep12_acc": float(acc_history[11]),
        "peak_acc": float(max(acc_history)),
        "final_acc": float(acc_history[-1]),
        "acc_history": acc_history,
        "cos_l1": cos_l1_history[-1],
        "cos_l2": cos_l2_history[-1],
        "cos_l1_history": cos_l1_history,
        "cos_l2_history": cos_l2_history,
        "init_diagnostics": init_diag,
        "b_drift_frob_history": b_drift_frob_history,
        "b_drift_rel_history": b_drift_rel_history,
        "b_erank_history": b_erank_history,
        "b_cond_history": b_cond_history,
    }


def build_mnist_configs() -> list[dict]:
    """Define Part A conditions: DFA Fair + 3x3 active Oja grid + high-drift stress check."""
    configs = [
        {
            "key": "dfa_fair",
            "label": "DFA Fair (eta=0)",
            "adapt_B": False,
            "eta_B0": 0.0,
            "lambda_a": 0.0,
            "oja_decorrelate": False,
            "in_grid": False,
        }
    ]
    for eta0 in MNIST_ETA_GRID:
        for lam in MNIST_LAM_GRID:
            configs.append(
                {
                    "key": f"eta{_fmt_float_tag(eta0)}_lam{_fmt_float_tag(lam)}",
                    "label": f"eta={eta0:g}, lam={_fmt_float_tag(lam)}",
                    "adapt_B": True,
                    "eta_B0": eta0,
                    "lambda_a": lam,
                    "oja_decorrelate": True,
                    "in_grid": True,
                }
            )
    configs.append(
        {
            "key": "eta0.5_lam0",
            "label": "Stress (eta=0.5, lam=0)",
            "adapt_B": True,
            "eta_B0": 0.50,
            "lambda_a": 0.0,
            "oja_decorrelate": True,
            "in_grid": False,
        }
    )
    return configs


def build_shd_configs() -> list[dict]:
    """Define Part B conditions matching Project 9.6 protocol across Oja x Anchor."""
    return [
        {
            "key": "dfa_fair",
            "label": "DFA Fair",
            "adapt_B": False,
            "eta_B0": 0.0,
            "lambda_a": 0.0,
            "oja_decorrelate": False,
        },
        {
            "key": "no_oja_anchor",
            "label": "9.6 Base (oja=F, lam=3e-4)",
            "adapt_B": True,
            "eta_B0": 0.15,
            "lambda_a": 3e-4,
            "oja_decorrelate": False,
        },
        {
            "key": "no_oja_free",
            "label": "No Oja Free (oja=F, lam=0)",
            "adapt_B": True,
            "eta_B0": 0.15,
            "lambda_a": 0.0,
            "oja_decorrelate": False,
        },
        {
            "key": "oja_anchor",
            "label": "Oja+Anchor (oja=T, lam=3e-4)",
            "adapt_B": True,
            "eta_B0": 0.15,
            "lambda_a": 3e-4,
            "oja_decorrelate": True,
        },
        {
            "key": "oja_free",
            "label": "Oja Free (oja=T, lam=0)",
            "adapt_B": True,
            "eta_B0": 0.15,
            "lambda_a": 0.0,
            "oja_decorrelate": True,
        },
        {
            "key": "oja_high",
            "label": "Oja High (eta=0.5, lam=0)",
            "adapt_B": True,
            "eta_B0": 0.50,
            "lambda_a": 0.0,
            "oja_decorrelate": True,
        },
    ]


def summarize_mnist_condition(cfg: dict, runs: list[dict], dfa_runs: list[dict]) -> dict:
    """Compute summary metrics, drift statistics, and paired t-tests for one Part A condition."""
    finals = [r["final_acc"] for r in runs]
    ep7s = [r["ep7_acc"] for r in runs]
    peaks = [r["peak_acc"] for r in runs]
    late_drops = [r["late_drop_ep7_to_ep8"] for r in runs]
    pk_drops = [r["peak_to_final_drop"] for r in runs]

    dr_rel = np.array([r["b_drift_rel_history"][-1] for r in runs], dtype=np.float64)
    er = np.array([r["b_erank_history"][-1] for r in runs], dtype=np.float64)
    cd = np.array([r["b_cond_history"][-1] for r in runs], dtype=np.float64)
    cos_last = np.array(
        [[r["cos_l1_history"][-1], r["cos_l2_history"][-1], r["cos_l3_history"][-1]] for r in runs],
        dtype=np.float64,
    )

    dfa_finals = [r["final_acc"] for r in dfa_runs]
    dfa_ep7s = [r["ep7_acc"] for r in dfa_runs]
    dfa_peaks = [r["peak_acc"] for r in dfa_runs]

    s2024 = next(r for r in runs if r["seed"] == 2024)
    return {
        "key": cfg["key"],
        "label": cfg["label"],
        "eta_B0": cfg["eta_B0"],
        "lambda_a": cfg["lambda_a"],
        "oja_decorrelate": cfg["oja_decorrelate"],
        "adapt_B": cfg["adapt_B"],
        "in_grid": cfg["in_grid"],
        "final_mean": float(np.mean(finals)),
        "final_std": float(np.std(finals)),
        "final_scores": finals,
        "ep7_mean": float(np.mean(ep7s)),
        "ep7_std": float(np.std(ep7s)),
        "peak_mean": float(np.mean(peaks)),
        "peak_std": float(np.std(peaks)),
        "mean_late_drop_ep7_to_ep8": float(np.mean(late_drops)),
        "max_peak_to_final_drop": float(np.max(pk_drops)),
        "seed2024_ep7": s2024["ep7_acc"],
        "seed2024_final": s2024["final_acc"],
        "seed2024_peak": s2024["peak_acc"],
        "seed2024_late_drop": s2024["late_drop_ep7_to_ep8"],
        "drift_rel_ep8_mean": dr_rel.mean(axis=0).tolist(),
        "drift_rel_ep8_max": float(np.max(dr_rel)),
        "drift_rel_l1_mean": float(dr_rel[:, 0].mean()),
        "erank_ep8_mean": er.mean(axis=0).tolist(),
        "cond_ep8_mean": cd.mean(axis=0).tolist(),
        "cos_ep8_mean": cos_last.mean(axis=0).tolist(),
        "vs_dfa_fair_final": _safe_paired_sig(finals, dfa_finals),
        "vs_dfa_fair_ep7": _safe_paired_sig(ep7s, dfa_ep7s),
        "vs_dfa_fair_peak": _safe_paired_sig(peaks, dfa_peaks),
    }


def summarize_shd_condition(
    cfg: dict,
    runs: list[dict],
    dfa_runs: list[dict],
    base_runs: list[dict],
) -> dict:
    """Compute summary metrics, drift statistics, and paired t-tests for one Part B condition."""
    finals = [r["final_acc"] for r in runs]
    peaks = [r["peak_acc"] for r in runs]
    ep4s = [r["ep4_acc"] for r in runs]
    ep12s = [r["ep12_acc"] for r in runs]

    dr_rel = np.array([r["b_drift_rel_history"][-1] for r in runs], dtype=np.float64)
    er = np.array([r["b_erank_history"][-1] for r in runs], dtype=np.float64)
    cd = np.array([r["b_cond_history"][-1] for r in runs], dtype=np.float64)
    cos_last = np.array([[r["cos_l1"], r["cos_l2"]] for r in runs], dtype=np.float64)

    return {
        "key": cfg["key"],
        "label": cfg["label"],
        "eta_B0": cfg["eta_B0"],
        "lambda_a": cfg["lambda_a"],
        "oja_decorrelate": cfg["oja_decorrelate"],
        "adapt_B": cfg["adapt_B"],
        "ep4_mean": float(np.mean(ep4s)),
        "ep4_std": float(np.std(ep4s)),
        "ep12_mean": float(np.mean(ep12s)),
        "ep12_std": float(np.std(ep12s)),
        "peak_mean": float(np.mean(peaks)),
        "peak_std": float(np.std(peaks)),
        "final_mean": float(np.mean(finals)),
        "final_std": float(np.std(finals)),
        "final_scores": finals,
        "peak_scores": peaks,
        "drift_rel_ep15_mean": dr_rel.mean(axis=0).tolist(),
        "drift_rel_ep15_max": float(np.max(dr_rel)),
        "erank_ep15_mean": er.mean(axis=0).tolist(),
        "cond_ep15_mean": cd.mean(axis=0).tolist(),
        "cos_ep15_mean": cos_last.mean(axis=0).tolist(),
        "vs_dfa_fair_final": _safe_paired_sig(finals, [r["final_acc"] for r in dfa_runs]),
        "vs_dfa_fair_peak": _safe_paired_sig(peaks, [r["peak_acc"] for r in dfa_runs]),
        "vs_base96_final": _safe_paired_sig(finals, [r["final_acc"] for r in base_runs]),
        "vs_base96_peak": _safe_paired_sig(peaks, [r["peak_acc"] for r in base_runs]),
    }


def render_plot(out_dir: Path, payload: dict) -> None:
    """Render 2x2 publication figure from saved `results_9_7_sweep.json`."""
    part_a = payload["part_a_temporal_mnist"]
    part_b = payload["part_b_real_shd"]
    stats_a = part_a["stats"]
    stats_b = part_b["stats"]
    raw_b = part_b["raw"]

    rc = {
        "font.size": 10.5,
        "axes.titlesize": 11.0,
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.4,
        "legend.fontsize": 8.6,
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))

        # Panel A: Temporal MNIST 3x3 Heatmap (Final Accuracy & Relative Drift)
        ax = axes[0, 0]
        acc_mat = np.zeros((len(MNIST_ETA_GRID), len(MNIST_LAM_GRID)))
        std_mat = np.zeros_like(acc_mat)
        drift_mat = np.zeros_like(acc_mat)
        pval_mat = np.ones_like(acc_mat)
        for i, eta0 in enumerate(MNIST_ETA_GRID):
            for j, lam in enumerate(MNIST_LAM_GRID):
                k = f"eta{_fmt_float_tag(eta0)}_lam{_fmt_float_tag(lam)}"
                st = stats_a[k]
                acc_mat[i, j] = st["final_mean"]
                std_mat[i, j] = st["final_std"]
                drift_mat[i, j] = st["drift_rel_l1_mean"] * 100.0
                pval_mat[i, j] = st["vs_dfa_fair_final"]["p_value"]

        vmin = min(75.0, float(acc_mat.min()) - 0.5)
        vmax = max(84.0, float(acc_mat.max()) + 0.5)
        im = ax.imshow(acc_mat, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Final Ep.8 Acc. (%)", fontsize=9.5)
        for i in range(len(MNIST_ETA_GRID)):
            for j in range(len(MNIST_LAM_GRID)):
                val = acc_mat[i, j]
                txt_col = "white" if val > (vmin + 0.62 * (vmax - vmin)) else "#111111"
                ax.text(
                    j,
                    i,
                    f"{val:.2f}% +/- {std_mat[i, j]:.2f}%\n"
                    f"drift={drift_mat[i, j]:.2f}% (p={pval_mat[i, j]:.3f})",
                    ha="center",
                    va="center",
                    color=txt_col,
                    fontsize=8.1,
                    fontweight="bold",
                )
        ax.set_xticks(range(len(MNIST_LAM_GRID)))
        ax.set_xticklabels([f"lam={_fmt_float_tag(v)}" for v in MNIST_LAM_GRID], fontsize=9.2)
        ax.set_yticks(range(len(MNIST_ETA_GRID)))
        ax.set_yticklabels([f"eta_B0={v:g}" for v in MNIST_ETA_GRID], fontsize=9.2)
        dfa_a = stats_a["dfa_fair"]
        ax.set_title(
            f"A. MNIST 3x3 Sweep (DFA Fair: {dfa_a['final_mean']:.2f}% +/- {dfa_a['final_std']:.2f}%)",
            fontweight="bold",
            fontsize=10.8,
        )

        # Panel B: Temporal MNIST Drift Magnitude vs Accuracy
        ax = axes[0, 1]
        ax.axhline(dfa_a["final_mean"], color="#2ca02c", ls="--", lw=2.0, label=f"DFA Fair ({dfa_a['final_mean']:.2f}%)")
        ax.axhspan(
            dfa_a["final_mean"] - dfa_a["final_std"],
            dfa_a["final_mean"] + dfa_a["final_std"],
            color="#2ca02c",
            alpha=0.12,
        )
        lam_colors = {0.0: "#1f77b4", 3e-4: "#ff7f0e", 1e-3: "#9467bd"}
        lam_markers = {0.0: "o", 3e-4: "s", 1e-3: "^"}
        for lam in MNIST_LAM_GRID:
            pts = [st for st in stats_a.values() if st["in_grid"] and abs(st["lambda_a"] - lam) < 1e-12]
            pts.sort(key=lambda s: s["drift_rel_l1_mean"])
            xs = [max(s["drift_rel_l1_mean"] * 100.0, 1e-3) for s in pts]
            ys = [s["final_mean"] for s in pts]
            yerr = [s["final_std"] for s in pts]
            ax.errorbar(
                xs,
                ys,
                yerr=yerr,
                fmt=f"{lam_markers[lam]}-",
                color=lam_colors[lam],
                lw=1.8,
                capsize=4,
                ms=6.5,
                label=f"Oja (lam={_fmt_float_tag(lam)})",
            )
        stress = stats_a["eta0.5_lam0"]
        ax.errorbar(
            [stress["drift_rel_l1_mean"] * 100.0],
            [stress["final_mean"]],
            yerr=[stress["final_std"]],
            fmt="D",
            color="#d62728",
            ms=7.0,
            capsize=4,
            label=f"Stress eta=0.5 ({stress['final_mean']:.2f}%)",
        )
        ax.set_xscale("log")
        ax.set_xlabel("Ep.8 Layer-1 Relative Drift ||dB_1||_F / ||B_0||_F (%) [log]")
        ax.set_ylabel("Final Test Accuracy (%)")
        ax.set_ylim(min(68.0, stress["final_mean"] - stress["final_std"] - 2.0), 87.0)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="lower left", fontsize=8.4, framealpha=0.95)
        ax.set_title("B. Temporal MNIST Accuracy vs. Active Drift", fontweight="bold", fontsize=10.8)

        # Panel C: Real SHD Factorial Comparison (Oja x Anchor)
        ax = axes[1, 0]
        order_b = ["dfa_fair", "no_oja_anchor", "no_oja_free", "oja_anchor", "oja_free", "oja_high"]
        short_b = [
            "DFA Fair",
            "9.6 Base\n(oja=F,\nlam=3e-4)",
            "No Oja\nFree\n(lam=0)",
            "Oja+\nAnchor\n(lam=3e-4)",
            "Oja Free\n(eta=0.15,\nlam=0)",
            "Oja High\n(eta=0.5,\nlam=0)",
        ]
        colors_b = ["#2ca02c", "#7f7f7f", "#8c564b", "#1f77b4", "#ff7f0e", "#d62728"]
        box_data = [[r["final_acc"] for r in raw_b[k]] for k in order_b]
        bp = ax.boxplot(
            box_data,
            tick_labels=short_b,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#111111", lw=1.8),
        )
        for patch, col in zip(bp["boxes"], colors_b):
            patch.set_facecolor(col)
            patch.set_alpha(0.50)
        for idx_b, (k, col) in enumerate(zip(order_b, colors_b), start=1):
            vals = [r["final_acc"] for r in raw_b[k]]
            jitter = np.linspace(-0.08, 0.08, len(vals))
            ax.scatter(
                np.full(len(vals), idx_b) + jitter,
                vals,
                color=col,
                edgecolor="#111111",
                s=34,
                zorder=5,
            )
            m_val = stats_b[k]["final_mean"]
            s_val = stats_b[k]["final_std"]
            ax.text(
                idx_b,
                max(vals) + 1.3,
                f"{m_val:.2f}%\n+/-{s_val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )
        max_shd_val = max(max(v) for v in box_data)
        min_shd_val = min(min(v) for v in box_data)
        ax.axhline(63.75, color="#9467bd", ls="--", lw=1.7, label="WT-DFA 9.6 Ref (63.75%)")
        ax.set_ylabel("Official Real SHD Final Test Accuracy (%)")
        ax.set_ylim(min(28.0, min_shd_val - 4.0), max(71.0, max_shd_val + 9.0))
        ax.grid(True, axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=8.0)
        ax.legend(loc="upper left", fontsize=8.6, framealpha=0.95)
        p_free = stats_b["oja_free"]["vs_dfa_fair_final"]["p_value"]
        ax.set_title(
            f"C. Real SHD 2x2 Sweep (Oja Free vs DFA Fair: p={p_free:.3f})",
            fontweight="bold",
            fontsize=10.8,
        )

        # Panel D: Real SHD Diagnostics Trajectory (Drift & Cosine L1 across 15 epochs)
        ax = axes[1, 1]
        ep_shd = np.arange(1, SHD_EPOCHS + 1)
        for k, col, ls, lbl in [
            ("dfa_fair", "#2ca02c", ":", "DFA Fair"),
            ("no_oja_anchor", "#7f7f7f", "--", "9.6 Base (oja=F, lam=3e-4)"),
            ("oja_anchor", "#1f77b4", "-.", "Oja+Anchor (lam=3e-4)"),
            ("oja_free", "#ff7f0e", "-", "Oja Free (lam=0)"),
            ("oja_high", "#d62728", "-", "Oja High (eta=0.5, lam=0)"),
        ]:
            dr_curves = np.array(
                [[ep_d[0] * 100.0 for ep_d in r["b_drift_rel_history"]] for r in raw_b[k]],
                dtype=np.float64,
            )
            mean_dr = dr_curves.mean(axis=0)
            ax.plot(ep_shd, mean_dr, color=col, ls=ls, lw=2.0, label=f"{lbl} (cos1={stats_b[k]['cos_ep15_mean'][0]:+.3f})")
        ax.set_xlabel("Training Epoch")
        ax.set_ylabel("Layer-1 Relative Drift ||dB_1||_F / ||B_0||_F (%)")
        ax.set_xticks([1, 3, 6, 9, 12, 15])
        ax.set_ylim(-0.3, 10.6)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8.2, framealpha=0.95)
        ax.set_title("D. Real SHD Drift Trajectories & Ep.15 Alignment", fontweight="bold", fontsize=10.8)

        plt.suptitle(
            "Project 9.7: Active Feedback-Plasticity & Oja Sweep (5 Paired Seeds)",
            fontsize=12.6,
            fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig_path = out_dir / "feedback_plasticity_sweep.png"
        plt.savefig(fig_path, dpi=240, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved figure: {fig_path}", flush=True)


def run_part_a(download_mnist: bool) -> dict:
    """Execute Part A: Temporal Spiking MNIST 5-seed active plasticity grid."""
    t0 = time.time()
    print("\n" + "=" * 78, flush=True)
    print("PART A: TEMPORAL SPIKING MNIST ACTIVE PLASTICITY SWEEP (L=3, 5 SEEDS)")
    print("=" * 78, flush=True)

    train_loader, test_loader = get_mnist_loaders(
        train_samples=MNIST_TRAIN_SAMPLES,
        test_samples=MNIST_TEST_SAMPLES,
        batch_size=MNIST_BATCH_SIZE,
        download=download_mnist,
    )
    test_gen = torch.Generator().manual_seed(2026)
    test_batches = [
        (encode_progressive_temporal_mnist(imgs, num_steps=MNIST_STEPS, generator=test_gen), targets)
        for imgs, targets in test_loader
    ]

    configs = build_mnist_configs()
    raw: dict[str, list[dict]] = {}
    for cfg in configs:
        t_c = time.time()
        runs = [run_mnist_seed(cfg, seed, train_loader, test_batches) for seed in SEEDS]
        raw[cfg["key"]] = runs
        print(
            f"  [MNIST] {cfg['label']:<25} ({time.time() - t_c:5.1f}s) | "
            f"Final={np.mean([r['final_acc'] for r in runs]):5.2f}% +/- {np.std([r['final_acc'] for r in runs]):4.2f}% | "
            f"Peak={np.mean([r['peak_acc'] for r in runs]):5.2f}%",
            flush=True,
        )

    dfa_runs = raw["dfa_fair"]
    stats = {
        cfg["key"]: summarize_mnist_condition(cfg, raw[cfg["key"]], dfa_runs)
        for cfg in configs
    }
    print("\n  Part A Summary vs. DFA Fair:", flush=True)
    for cfg in configs:
        st = stats[cfg["key"]]
        vs = st["vs_dfa_fair_final"]
        print(
            f"    {cfg['key']:<18} | Final {st['final_mean']:5.2f}% +/- {st['final_std']:4.2f}% "
            f"(d={vs['diff_mean']:+.2f}%, p={vs['p_value']:.4f}) | "
            f"drift_rel={[round(x, 5) for x in st['drift_rel_ep8_mean']]} | "
            f"s2024 Ep7->8={st['seed2024_ep7']:.2f}%->{st['seed2024_final']:.2f}%",
            flush=True,
        )

    return {
        "epochs": MNIST_EPOCHS,
        "num_steps": MNIST_STEPS,
        "decision_start": MNIST_DEC_START,
        "hidden_dims": list(MNIST_HIDDEN),
        "train_samples": MNIST_TRAIN_SAMPLES,
        "test_samples": MNIST_TEST_SAMPLES,
        "test_encoding_seed": 2026,
        "eta_grid": MNIST_ETA_GRID,
        "lambda_grid": MNIST_LAM_GRID,
        "configs": configs,
        "stats": stats,
        "raw": raw,
        "elapsed_seconds": float(time.time() - t0),
    }


def run_part_b() -> dict:
    """Execute Part B: Official Real SHD 5-seed Oja x Anchor sweep."""
    t0 = time.time()
    print("\n" + "=" * 78, flush=True)
    print("PART B: OFFICIAL REAL SHD OJA x ANCHOR SWEEP (L=2, 5 SEEDS)")
    print("=" * 78, flush=True)

    X_tr, y_tr = load_shd_split(
        split="train",
        num_steps=SHD_STEPS,
        n_channels=SHD_CHANNELS,
        count_mode="log1p",
    )
    X_te, y_te = load_shd_split(
        split="test",
        num_steps=SHD_STEPS,
        n_channels=SHD_CHANNELS,
        count_mode="log1p",
    )
    print(f"  Loaded Real SHD: Train={tuple(X_tr.shape)} Test={tuple(X_te.shape)}", flush=True)

    configs = build_shd_configs()
    raw: dict[str, list[dict]] = {}
    for cfg in configs:
        t_c = time.time()
        runs = [run_shd_seed(cfg, seed, X_tr, y_tr, X_te, y_te) for seed in SEEDS]
        raw[cfg["key"]] = runs
        print(
            f"  [SHD]   {cfg['label']:<27} ({time.time() - t_c:5.1f}s) | "
            f"Final={np.mean([r['final_acc'] for r in runs]):5.2f}% +/- {np.std([r['final_acc'] for r in runs]):4.2f}% | "
            f"Peak={np.mean([r['peak_acc'] for r in runs]):5.2f}%",
            flush=True,
        )

    dfa_runs = raw["dfa_fair"]
    base_runs = raw["no_oja_anchor"]
    stats = {
        cfg["key"]: summarize_shd_condition(cfg, raw[cfg["key"]], dfa_runs, base_runs)
        for cfg in configs
    }
    print("\n  Part B Summary vs. DFA Fair & 9.6 Base:", flush=True)
    for cfg in configs:
        st = stats[cfg["key"]]
        vs_dfa = st["vs_dfa_fair_final"]
        vs_b = st["vs_base96_final"]
        print(
            f"    {cfg['key']:<15} | Final {st['final_mean']:5.2f}% +/- {st['final_std']:4.2f}% "
            f"(vs DFA {vs_dfa['diff_mean']:+.2f}%, p={vs_dfa['p_value']:.4f} | "
            f"vs Base9.6 {vs_b['diff_mean']:+.2f}%, p={vs_b['p_value']:.4f}) | "
            f"drift={[round(x, 4) for x in st['drift_rel_ep15_mean']]} | "
            f"erank={[round(x, 2) for x in st['erank_ep15_mean']]}",
            flush=True,
        )

    return {
        "epochs": SHD_EPOCHS,
        "num_steps": SHD_STEPS,
        "n_channels": SHD_CHANNELS,
        "decision_start": SHD_DEC_START,
        "hidden_dims": list(SHD_HIDDEN),
        "batch_size": SHD_BATCH_SIZE,
        "count_mode": "log1p",
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "configs": configs,
        "stats": stats,
        "raw": raw,
        "elapsed_seconds": float(time.time() - t0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 9.7: Active Feedback Plasticity & Oja Sweep")
    parser.add_argument("--plot-only", action="store_true", help="Re-render figure from saved results_9_7_sweep.json")
    parser.add_argument("--download", action="store_true", help="Allow torchvision to download MNIST if missing")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "results_9_7_sweep.json"
    if args.plot_only:
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        render_plot(out_dir, payload)
        return

    torch.set_num_threads(4)
    t_start = time.time()

    part_a = run_part_a(download_mnist=args.download)
    partial_payload = {
        "seeds": SEEDS,
        "torch_num_threads": 4,
        "part_a_temporal_mnist": part_a,
    }
    checkpoint_path = out_dir / "results_9_7_part_a_checkpoint.json"
    with open(checkpoint_path, "w", encoding="utf-8") as f:
        json.dump(partial_payload, f, indent=2)

    part_b = run_part_b()
    elapsed = float(time.time() - t_start)

    payload = {
        "seeds": SEEDS,
        "torch_num_threads": 4,
        "part_a_temporal_mnist": part_a,
        "part_b_real_shd": part_b,
        "elapsed_seconds": elapsed,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    print(f"\n[OK] Saved sweep metrics: {json_path} (total elapsed: {elapsed:.1f}s)", flush=True)

    render_plot(out_dir, payload)


if __name__ == "__main__":
    main()
