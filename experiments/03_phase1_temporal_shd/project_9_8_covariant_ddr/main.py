"""
Project 9.8: Spike-Covariant Dynamic Dendritic Routing (DDR)
============================================================
Evaluates Spike-Covariant DDR (error-modulated gate + natural high-pass
spike-readout temporal covariance inside stabilized Oja/Momentum/Anchor updates)
across the four core paired 5-seed benchmarks against controlled DFA Fair,
error-only DDR, and weight-transported WT-DFA (Symmetric e-prop):
  - Track A: Held-out Temporal XOR (L=4 and L=5, 40 epochs)
  - Track B: Sequential Temporal MNIST (L=3, 196--128--96--64--10, 8 epochs)
  - Track C: 20-Class Synthetic Cochlear Formant Digits (SCFD, L=2, 12 epochs)
  - Track D: Official 20-Class ZenkeLab Real SHD (L=2, 8,156/2,264, 15 epochs)
"""

from __future__ import annotations

import argparse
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
    generate_cochlear_shd_digits,
    generate_temporal_xor,
    get_mnist_loaders,
    load_shd_split,
    paired_significance,
)
from ddr_lab.analysis.metrics import extract_feedback_tensors, svd_feedback_diagnostics

torch.set_num_threads(4)

SEEDS = [42, 7, 13, 99, 2024]

TRACK_A_DEPTHS: dict[int, tuple[int, ...]] = {
    4: (20, 16, 12, 10),
    5: (20, 18, 16, 14, 12),
}


def measure_cosines(model: DDRv4RecurrentSNN, mode: str) -> list[float]:
    """Compute Frobenius cosine similarity between active B_l and downstream W_eff,l^T."""
    if mode == "sym_eprop":
        return [1.0 for _ in range(model.depth)]
    return [float(x) for x in model.get_alignment_cosines()]


def _diag_mode(mode: str) -> str:
    return "sym_eprop" if mode == "sym_eprop" else "ddr"


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, raw_p) in enumerate(ordered):
        corr = min(1.0, (m - idx) * float(raw_p))
        running_max = max(running_max, corr)
        adjusted[name] = float(running_max)
    return adjusted


def _paired_summary(scores_a: list[float], scores_b: list[float]) -> dict[str, float]:
    """Return mean paired difference (a - b), t-statistic, and two-sided p-value."""
    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    t_stat, p_val = paired_significance(scores_a, scores_b)
    return {
        "diff_mean": float((arr_a - arr_b).mean()),
        "diff_std": float((arr_a - arr_b).std(ddof=0)),
        "t_stat": float(t_stat),
        "p_value": float(p_val),
    }


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _step_kwargs_for_mode(
    mode: str,
    decision_start: int,
    *,
    eta_ep: float,
    oja_v4: bool,
    anchor_v4: float,
    use_readout_trace_v4: bool,
    gate_steepness: float = 1.2,
    cov_weight: float = 1.0,
    anchor_cov: float = 3e-4,
) -> dict[str, Any]:
    """Construct controlled local_train_step kwargs matching fixed/error-only/covariant protocols."""
    common: dict[str, Any] = {
        "decision_start": decision_start,
        "beta": 0.85,
        "beta_ap": 0.92,
        "gate_mode": "v4",
        "epsi_decay": 0.0,
        "gate_steepness": gate_steepness,
        "depth_scale_lr": True,
    }
    if mode == "dfa_fair":
        return {
            **common,
            "eta_B": 0.0,
            "adapt_B": False,
            "oja_decorrelate": False,
            "anchor_decay": 0.0,
            "use_readout_trace": use_readout_trace_v4,
            "feedback_mode": "dfa",
            "cov_weight": 0.0,
        }
    if mode == "sym_eprop":
        return {
            **common,
            "eta_B": 0.0,
            "adapt_B": False,
            "oja_decorrelate": False,
            "anchor_decay": 0.0,
            "use_readout_trace": use_readout_trace_v4,
            "feedback_mode": "symmetric",
            "cov_weight": 0.0,
        }
    if mode in {"ddr_v4", "ddr_v4_matched"}:
        return {
            **common,
            "eta_B": eta_ep,
            "adapt_B": True,
            "oja_decorrelate": oja_v4,
            "anchor_decay": anchor_v4,
            "use_readout_trace": use_readout_trace_v4,
            "feedback_mode": "ddr",
            "cov_weight": 0.0,
        }
    if mode in {"ddr_v4_cov", "ddr_cov_only"}:
        return {
            **common,
            "eta_B": eta_ep,
            "adapt_B": True,
            "oja_decorrelate": True,
            "anchor_decay": anchor_cov,
            "use_readout_trace": use_readout_trace_v4,
            "feedback_mode": "ddr",
            "cov_weight": cov_weight,
            "cov_beta": 0.80,
            "err_b_weight": 0.0 if mode == "ddr_cov_only" else 1.0,
        }
    raise ValueError(f"Unknown mode: {mode!r}")


def run_track_a_xor(seeds: list[int]) -> dict[str, Any]:
    """Track A: Held-out Temporal XOR at L=4 and L=5 (matching Project 9.1 protocol)."""
    print("\n" + "=" * 78)
    print("TRACK A: HELD-OUT TEMPORAL XOR (L=4 & L=5, N=5 SEEDS)")
    print("=" * 78)
    X_train, y_train = generate_temporal_xor(batch_size=640, num_steps=20, seed=100)
    X_test, y_test = generate_temporal_xor(batch_size=640, num_steps=20, seed=2026)

    modes = ["dfa_fair", "ddr_v4", "ddr_v4_cov"]
    depths_out: dict[str, Any] = {}

    for depth, hidden_dims in TRACK_A_DEPTHS.items():
        print(f"\n[XOR L={depth}] hidden={hidden_dims}")
        runs_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

        for mode in modes:
            for seed in seeds:
                _seed_everything(seed)
                model = DDRv4RecurrentSNN(
                    n_in=5,
                    hidden_dims=hidden_dims,
                    n_out=2,
                    alpha=0.92,
                    threshold_lr=0.005,
                    feedback_radius=0.40,
                    max_rec_norm=2.5,
                    use_leaky_readout=False,
                    seed=seed,
                )
                ref_bs = extract_feedback_tensors(model, mode=_diag_mode(mode))
                optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
                loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)

                acc_hist: list[float] = []
                cos_hist: list[list[float]] = []
                first_95: int | None = None
                for ep in range(1, 41):
                    eta_ep = 0.15 * (0.90 ** (ep - 1)) if mode == "ddr_v4_cov" else (0.15 if mode == "ddr_v4" else 0.0)
                    kwargs = _step_kwargs_for_mode(
                        mode,
                        14,
                        eta_ep=eta_ep,
                        oja_v4=False,
                        anchor_v4=0.0,
                        use_readout_trace_v4=False,
                        cov_weight=0.5,
                        anchor_cov=3e-4,
                    )
                    for xb, yb in loader:
                        model.local_train_step(xb, yb, optimizer, **kwargs)
                    acc = model.evaluate(X_test, y_test, decision_start=14) * 100.0
                    acc_hist.append(float(acc))
                    cos_hist.append(measure_cosines(model, mode))
                    if first_95 is None and acc >= 95.0:
                        first_95 = ep

                diag_fin = svd_feedback_diagnostics(model, mode=_diag_mode(mode), ref_bs=ref_bs)
                runs_by_mode[mode].append(
                    {
                        "seed": seed,
                        "mode": mode,
                        "transition_epoch": first_95,
                        "sustained": bool(first_95 is not None and acc_hist[-1] >= 90.0),
                        "peak_acc": float(max(acc_hist)),
                        "final_acc": float(acc_hist[-1]),
                        "acc_history": acc_hist,
                        "final_cos": cos_hist[-1],
                        "mean_final_cos": float(np.mean(cos_hist[-1])),
                        "final_drift_rel": diag_fin["drift_rel"],
                        "final_erank": diag_fin["erank"],
                    }
                )
                del model, optimizer, loader
                gc.collect()

            runs = runs_by_mode[mode]
            sust = sum(1 for r in runs if r["sustained"])
            trans = [r["transition_epoch"] for r in runs if r["transition_epoch"] is not None]
            t_mean = float(np.mean(trans)) if trans else float("nan")
            t_std = float(np.std(trans, ddof=0)) if trans else float("nan")
            c_mat = np.array([r["final_cos"] for r in runs], dtype=np.float64)
            print(
                f"  {mode:<11} | sust={sust}/5 | ep95={t_mean:4.1f}+/-{t_std:3.1f} | "
                f"peak={np.mean([r['peak_acc'] for r in runs]):6.2f}% | "
                f"fin={np.mean([r['final_acc'] for r in runs]):6.2f}% | "
                f"cos_mean={np.round(c_mat.mean(axis=0), 3).tolist()}"
            )

        stats_out: dict[str, Any] = {}
        for m in modes:
            runs = runs_by_mode[m]
            trans = [r["transition_epoch"] for r in runs if r["transition_epoch"] is not None]
            stats_out[m] = {
                "sustained_count": int(sum(1 for r in runs if r["sustained"])),
                "mean_transition_epoch": float(np.mean(trans)) if trans else None,
                "std_transition_epoch": float(np.std(trans, ddof=0)) if trans else None,
                "peak_mean": float(np.mean([r["peak_acc"] for r in runs])),
                "peak_std": float(np.std([r["peak_acc"] for r in runs], ddof=0)),
                "final_mean": float(np.mean([r["final_acc"] for r in runs])),
                "final_std": float(np.std([r["final_acc"] for r in runs], ddof=0)),
                "final_cos_mean": np.array([r["final_cos"] for r in runs]).mean(axis=0).tolist(),
                "final_cos_all_layers_mean": float(np.mean([r["mean_final_cos"] for r in runs])),
                "final_drift_rel_mean": np.array([r["final_drift_rel"] for r in runs]).mean(axis=0).tolist(),
            }

        cov_trans = [float(r["transition_epoch"]) for r in runs_by_mode["ddr_v4_cov"]]
        v4_trans = [float(r["transition_epoch"]) for r in runs_by_mode["ddr_v4"]]
        dfa_trans = [float(r["transition_epoch"]) for r in runs_by_mode["dfa_fair"]]
        cov_cos = [r["mean_final_cos"] for r in runs_by_mode["ddr_v4_cov"]]
        v4_cos = [r["mean_final_cos"] for r in runs_by_mode["ddr_v4"]]
        dfa_cos = [r["mean_final_cos"] for r in runs_by_mode["dfa_fair"]]

        depths_out[str(depth)] = {
            "hidden_dims": list(hidden_dims),
            "runs": runs_by_mode,
            "stats": stats_out,
            "paired_ep95_cov_vs_ddr_v4": _paired_summary(cov_trans, v4_trans),
            "paired_ep95_cov_vs_dfa_fair": _paired_summary(cov_trans, dfa_trans),
            "paired_cos_cov_vs_ddr_v4": _paired_summary(cov_cos, v4_cos),
            "paired_cos_cov_vs_dfa_fair": _paired_summary(cov_cos, dfa_cos),
        }

    del X_train, y_train, X_test, y_test
    gc.collect()
    return {"config": {"epochs": 40, "batch_size": 64, "train_samples": 640, "test_samples": 640, "lr": 0.03, "cov_weight": 0.5, "eta_B0": 0.15, "anneal": 0.90, "anchor_cov": 3e-4}, "depths": depths_out}


def run_track_b_mnist(seeds: list[int], download: bool = False) -> dict[str, Any]:
    """Track B: Sequential Temporal MNIST (L=3, 8 epochs, frozen seed=2026 test)."""
    print("\n" + "=" * 78)
    print("TRACK B: SEQUENTIAL TEMPORAL MNIST (L=3, 3,200/2,000, N=5 SEEDS)")
    print("=" * 78)
    train_loader_raw, test_loader_raw = get_mnist_loaders(train_samples=3200, test_samples=2000, batch_size=64, download=download)
    train_images = [(imgs.clone(), tgts.clone()) for imgs, tgts in train_loader_raw]
    test_gen = torch.Generator().manual_seed(2026)
    test_batches = [(encode_progressive_temporal_mnist(imgs, num_steps=16, generator=test_gen), tgts.clone()) for imgs, tgts in test_loader_raw]

    modes = ["dfa_fair", "ddr_v4", "ddr_v4_cov"]
    runs_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

    for mode in modes:
        for seed in seeds:
            _seed_everything(seed)
            model = DDRv4RecurrentSNN(
                n_in=196,
                hidden_dims=(128, 96, 64),
                n_out=10,
                alpha=0.90,
                threshold_lr=0.0,
                feedback_radius=0.12,
                max_rec_norm=2.5,
                use_leaky_readout=True,
                rec_init_scale=0.25,
                seed=seed,
            )
            ref_bs = extract_feedback_tensors(model, mode=_diag_mode(mode))
            optimizer = torch.optim.Adam(model.parameters(), lr=0.010)
            gen = torch.Generator().manual_seed(seed)
            flat_imgs = torch.cat([x for x, _ in train_images], dim=0)
            flat_tgts = torch.cat([y for _, y in train_images], dim=0)
            loader = DataLoader(TensorDataset(flat_imgs, flat_tgts), batch_size=64, shuffle=True, generator=gen)

            acc_hist: list[float] = []
            cos_hist: list[list[float]] = []
            drift_rel_hist: list[list[float]] = []
            erank_hist: list[list[float]] = []
            cond_hist: list[list[float]] = []

            for ep in range(1, 9):
                eta0 = 0.08 if mode == "ddr_v4_cov" else (8e-4 if mode == "ddr_v4" else 0.0)
                eta_ep = eta0 * (0.75 ** (ep - 1))
                kwargs = _step_kwargs_for_mode(
                    mode,
                    11,
                    eta_ep=eta_ep,
                    oja_v4=True,
                    anchor_v4=0.005,
                    use_readout_trace_v4=False,
                    cov_weight=1.0,
                    anchor_cov=3e-4,
                )
                for xb_img, yb in loader:
                    sp = encode_progressive_temporal_mnist(xb_img, num_steps=16)
                    model.local_train_step(sp, yb, optimizer, **kwargs)

                c_tot, n_tot = 0.0, 0
                for sx, sy in test_batches:
                    bs = int(sy.shape[0])
                    c_tot += model.evaluate(sx, sy, decision_start=11) * bs
                    n_tot += bs
                acc_hist.append(float((c_tot / max(1, n_tot)) * 100.0))
                cos_hist.append(measure_cosines(model, mode))
                diag = svd_feedback_diagnostics(model, mode=_diag_mode(mode), ref_bs=ref_bs)
                drift_rel_hist.append([float(x) for x in diag["drift_rel"]])
                erank_hist.append([float(x) for x in diag["erank"]])
                cond_hist.append([float(x) for x in diag["cond"]])

            runs_by_mode[mode].append(
                {
                    "seed": seed,
                    "mode": mode,
                    "ep7_acc": float(acc_hist[-2]),
                    "peak_acc": float(max(acc_hist)),
                    "final_acc": float(acc_hist[-1]),
                    "test_acc_history": acc_hist,
                    "cos_history": cos_hist,
                    "b_drift_rel_history": drift_rel_hist,
                    "b_erank_history": erank_hist,
                    "b_cond_history": cond_hist,
                }
            )
            del model, optimizer, loader, flat_imgs, flat_tgts
            gc.collect()

        runs = runs_by_mode[mode]
        cos_f = np.array([r["cos_history"][-1] for r in runs]).mean(axis=0)
        dr_f = np.array([r["b_drift_rel_history"][-1] for r in runs]).mean(axis=0) * 100.0
        er_f = np.array([r["b_erank_history"][-1] for r in runs]).mean(axis=0)
        print(
            f"  {mode:<11} | peak={np.mean([r['peak_acc'] for r in runs]):5.2f}%+/-{np.std([r['peak_acc'] for r in runs], ddof=0):4.2f}% | "
            f"fin={np.mean([r['final_acc'] for r in runs]):5.2f}%+/-{np.std([r['final_acc'] for r in runs], ddof=0):4.2f}% | "
            f"cos={np.round(cos_f, 3).tolist()} | drift%={np.round(dr_f, 2).tolist()} | erank={np.round(er_f, 2).tolist()}"
        )

    stats_out = {
        m: {
            "ep7_mean": float(np.mean([r["ep7_acc"] for r in runs_by_mode[m]])),
            "peak_mean": float(np.mean([r["peak_acc"] for r in runs_by_mode[m]])),
            "peak_std": float(np.std([r["peak_acc"] for r in runs_by_mode[m]], ddof=0)),
            "final_mean": float(np.mean([r["final_acc"] for r in runs_by_mode[m]])),
            "final_std": float(np.std([r["final_acc"] for r in runs_by_mode[m]], ddof=0)),
            "cos_final_mean": np.array([r["cos_history"][-1] for r in runs_by_mode[m]]).mean(axis=0).tolist(),
            "drift_rel_pct_final_mean": (np.array([r["b_drift_rel_history"][-1] for r in runs_by_mode[m]]).mean(axis=0) * 100.0).tolist(),
            "erank_final_mean": np.array([r["b_erank_history"][-1] for r in runs_by_mode[m]]).mean(axis=0).tolist(),
        }
        for m in modes
    }
    del train_loader_raw, test_loader_raw, train_images, test_batches
    gc.collect()
    return {
        "config": {"epochs": 8, "batch_size": 64, "train_samples": 3200, "test_samples": 2000, "lr": 0.010, "cov_eta_B0": 0.08, "anneal": 0.75, "anchor_cov": 3e-4},
        "runs": runs_by_mode,
        "stats": stats_out,
        "paired_final_cov_vs_dfa_fair": _paired_summary([r["final_acc"] for r in runs_by_mode["ddr_v4_cov"]], [r["final_acc"] for r in runs_by_mode["dfa_fair"]]),
        "paired_final_cov_vs_ddr_v4": _paired_summary([r["final_acc"] for r in runs_by_mode["ddr_v4_cov"]], [r["final_acc"] for r in runs_by_mode["ddr_v4"]]),
        "paired_peak_cov_vs_dfa_fair": _paired_summary([r["peak_acc"] for r in runs_by_mode["ddr_v4_cov"]], [r["peak_acc"] for r in runs_by_mode["dfa_fair"]]),
        "paired_cos_l1_cov_vs_dfa_fair": _paired_summary([r["cos_history"][-1][0] for r in runs_by_mode["ddr_v4_cov"]], [r["cos_history"][-1][0] for r in runs_by_mode["dfa_fair"]]),
    }


def run_track_c_scfd(seeds: list[int]) -> dict[str, Any]:
    """Track C: 20-Class Cochlear Formant Digits (SCFD, L=2, 12 epochs) with full drift/SVD logs."""
    print("\n" + "=" * 78)
    print("TRACK C: 20-CLASS COCHLEAR FORMANT DIGITS (SCFD, 1,600/400, N=5 SEEDS)")
    print("=" * 78)
    X_tr, y_tr = generate_cochlear_shd_digits(n_samples=1600, num_steps=25, n_channels=70, n_classes=20, seed=10, split="train")
    X_te, y_te = generate_cochlear_shd_digits(n_samples=400, num_steps=25, n_channels=70, n_classes=20, seed=20, split="test")

    modes = ["dfa_fair", "ddr_v4", "ddr_v4_cov"]
    runs_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

    for mode in modes:
        for seed in seeds:
            _seed_everything(seed)
            model = DDRv4RecurrentSNN(
                n_in=70,
                hidden_dims=(128, 64),
                n_out=20,
                alpha=0.90,
                threshold_lr=0.0,
                feedback_radius=0.12,
                max_rec_norm=2.5,
                use_leaky_readout=True,
                rec_init_scale=0.25,
                seed=seed,
            )
            ref_bs = extract_feedback_tensors(model, mode=_diag_mode(mode))
            optimizer = torch.optim.Adam(model.parameters(), lr=0.012)
            loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)

            acc_hist: list[float] = []
            cos_hist: list[list[float]] = []
            drift_rel_hist: list[list[float]] = []
            erank_hist: list[list[float]] = []
            cond_hist: list[list[float]] = []

            for ep in range(1, 13):
                eta0 = 0.15 if mode == "ddr_v4_cov" else (1.5e-3 if mode == "ddr_v4" else 0.0)
                eta_ep = eta0 * (0.85 ** (ep - 1))
                kwargs = _step_kwargs_for_mode(
                    mode,
                    18,
                    eta_ep=eta_ep,
                    oja_v4=True,
                    anchor_v4=0.005,
                    use_readout_trace_v4=True,
                    gate_steepness=1.1,
                    cov_weight=1.0,
                    anchor_cov=3e-4,
                )
                for xb, yb in loader:
                    model.local_train_step(xb, yb, optimizer, **kwargs)
                acc_hist.append(model.evaluate(X_te, y_te, decision_start=18) * 100.0)
                cos_hist.append(measure_cosines(model, mode))
                diag = svd_feedback_diagnostics(model, mode=_diag_mode(mode), ref_bs=ref_bs)
                drift_rel_hist.append([float(x) for x in diag["drift_rel"]])
                erank_hist.append([float(x) for x in diag["erank"]])
                cond_hist.append([float(x) for x in diag["cond"]])

            runs_by_mode[mode].append(
                {
                    "seed": seed,
                    "mode": mode,
                    "ep4_acc": float(acc_hist[3]),
                    "peak_acc": float(max(acc_hist)),
                    "final_acc": float(acc_hist[-1]),
                    "test_acc_history": acc_hist,
                    "cos_history": cos_hist,
                    "b_drift_rel_history": drift_rel_hist,
                    "b_erank_history": erank_hist,
                    "b_cond_history": cond_hist,
                }
            )
            del model, optimizer, loader
            gc.collect()

        runs = runs_by_mode[mode]
        cos_f = np.array([r["cos_history"][-1] for r in runs]).mean(axis=0)
        dr_f = np.array([r["b_drift_rel_history"][-1] for r in runs]).mean(axis=0) * 100.0
        er_f = np.array([r["b_erank_history"][-1] for r in runs]).mean(axis=0)
        print(
            f"  {mode:<11} | ep4={np.mean([r['ep4_acc'] for r in runs]):5.2f}% | "
            f"peak={np.mean([r['peak_acc'] for r in runs]):5.2f}% | "
            f"fin={np.mean([r['final_acc'] for r in runs]):5.2f}%+/-{np.std([r['final_acc'] for r in runs], ddof=0):4.2f}% | "
            f"cos={np.round(cos_f, 3).tolist()} | drift%={np.round(dr_f, 2).tolist()} | erank={np.round(er_f, 2).tolist()}"
        )

    stats_out = {
        m: {
            "ep4_mean": float(np.mean([r["ep4_acc"] for r in runs_by_mode[m]])),
            "ep4_std": float(np.std([r["ep4_acc"] for r in runs_by_mode[m]], ddof=0)),
            "peak_mean": float(np.mean([r["peak_acc"] for r in runs_by_mode[m]])),
            "peak_std": float(np.std([r["peak_acc"] for r in runs_by_mode[m]], ddof=0)),
            "final_mean": float(np.mean([r["final_acc"] for r in runs_by_mode[m]])),
            "final_std": float(np.std([r["final_acc"] for r in runs_by_mode[m]], ddof=0)),
            "cos_final_mean": np.array([r["cos_history"][-1] for r in runs_by_mode[m]]).mean(axis=0).tolist(),
            "drift_rel_pct_final_mean": (np.array([r["b_drift_rel_history"][-1] for r in runs_by_mode[m]]).mean(axis=0) * 100.0).tolist(),
            "erank_final_mean": np.array([r["b_erank_history"][-1] for r in runs_by_mode[m]]).mean(axis=0).tolist(),
        }
        for m in modes
    }
    del X_tr, y_tr, X_te, y_te
    gc.collect()
    return {
        "config": {"epochs": 12, "batch_size": 64, "train_samples": 1600, "test_samples": 400, "lr": 0.012, "cov_eta_B0": 0.15, "anneal": 0.85, "anchor_cov": 3e-4},
        "runs": runs_by_mode,
        "stats": stats_out,
        "paired_ep4_cov_vs_dfa_fair": _paired_summary([r["ep4_acc"] for r in runs_by_mode["ddr_v4_cov"]], [r["ep4_acc"] for r in runs_by_mode["dfa_fair"]]),
        "paired_ep4_cov_vs_ddr_v4": _paired_summary([r["ep4_acc"] for r in runs_by_mode["ddr_v4_cov"]], [r["ep4_acc"] for r in runs_by_mode["ddr_v4"]]),
        "paired_final_cov_vs_dfa_fair": _paired_summary([r["final_acc"] for r in runs_by_mode["ddr_v4_cov"]], [r["final_acc"] for r in runs_by_mode["dfa_fair"]]),
        "paired_final_cov_vs_ddr_v4": _paired_summary([r["final_acc"] for r in runs_by_mode["ddr_v4_cov"]], [r["final_acc"] for r in runs_by_mode["ddr_v4"]]),
    }


def run_track_d_real_shd(seeds: list[int], legacy_no_gen: bool = False) -> dict[str, Any]:
    """Track D: Official ZenkeLab 20-Class Real SHD (8,156/2,264, 15 epochs)."""
    print("\n" + "=" * 78)
    print("TRACK D: OFFICIAL REAL SHD 20-CLASS SPOKEN DIGITS (8,156/2,264, N=5 SEEDS)")
    print("=" * 78)
    X_tr, y_tr = load_shd_split(split="train", num_steps=30, n_channels=140, count_mode="log1p")
    X_te, y_te = load_shd_split(split="test", num_steps=30, n_channels=140, count_mode="log1p")

    modes = ["dfa_fair", "ddr_v4", "sym_eprop", "ddr_v4_cov"]
    runs_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

    for mode in modes:
        for seed in seeds:
            _seed_everything(seed)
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
            ref_bs = extract_feedback_tensors(model, mode=_diag_mode(mode))
            optimizer = torch.optim.Adam(model.parameters(), lr=0.009)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15, eta_min=1e-3)
            if legacy_no_gen:
                loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=160, shuffle=True)
            else:
                gen = torch.Generator().manual_seed(seed)
                loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=160, shuffle=True, generator=gen)

            acc_hist: list[float] = []
            cos_hist: list[list[float]] = []
            drift_rel_hist: list[list[float]] = []
            erank_hist: list[list[float]] = []
            cond_hist: list[list[float]] = []

            for ep in range(1, 16):
                eta0 = 0.35 if mode == "ddr_v4_cov" else (0.15 if mode == "ddr_v4" else 0.0)
                eta_ep = eta0 * (0.90 ** (ep - 1))
                kwargs = _step_kwargs_for_mode(
                    mode,
                    20,
                    eta_ep=eta_ep,
                    oja_v4=False,
                    anchor_v4=3e-4,
                    use_readout_trace_v4=True,
                    gate_steepness=1.2,
                    cov_weight=1.0,
                    anchor_cov=3e-4,
                )
                for xb, yb in loader:
                    model.local_train_step(xb, yb, optimizer, **kwargs)
                scheduler.step()
                acc_hist.append(model.evaluate(X_te, y_te, decision_start=20) * 100.0)
                cos_hist.append(measure_cosines(model, mode))
                diag = svd_feedback_diagnostics(model, mode=_diag_mode(mode), ref_bs=ref_bs)
                drift_rel_hist.append([float(x) for x in diag["drift_rel"]])
                erank_hist.append([float(x) for x in diag["erank"]])
                cond_hist.append([float(x) for x in diag["cond"]])

            runs_by_mode[mode].append(
                {
                    "seed": seed,
                    "mode": mode,
                    "ep4_acc": float(acc_hist[3]),
                    "ep8_acc": float(acc_hist[7]),
                    "ep12_acc": float(acc_hist[11]),
                    "peak_acc": float(max(acc_hist)),
                    "final_acc": float(acc_hist[-1]),
                    "acc_history": acc_hist,
                    "cos_history": cos_hist,
                    "b_drift_rel_history": drift_rel_hist,
                    "b_erank_history": erank_hist,
                    "b_cond_history": cond_hist,
                }
            )
            del model, optimizer, scheduler, loader
            gc.collect()

        runs = runs_by_mode[mode]
        cos_f = np.array([r["cos_history"][-1] for r in runs]).mean(axis=0)
        dr_f = np.array([r["b_drift_rel_history"][-1] for r in runs]).mean(axis=0) * 100.0
        er_f = np.array([r["b_erank_history"][-1] for r in runs]).mean(axis=0)
        print(
            f"  {mode:<11} | ep4={np.mean([r['ep4_acc'] for r in runs]):5.2f}% | ep12={np.mean([r['ep12_acc'] for r in runs]):5.2f}% | "
            f"peak={np.mean([r['peak_acc'] for r in runs]):5.2f}% | "
            f"fin={np.mean([r['final_acc'] for r in runs]):5.2f}%+/-{np.std([r['final_acc'] for r in runs], ddof=0):4.2f}% | "
            f"cos={np.round(cos_f, 3).tolist()} | drift%={np.round(dr_f, 1).tolist()} | erank={np.round(er_f, 2).tolist()}"
        )

    stats_out = {
        m: {
            "ep4_mean": float(np.mean([r["ep4_acc"] for r in runs_by_mode[m]])),
            "ep8_mean": float(np.mean([r["ep8_acc"] for r in runs_by_mode[m]])),
            "ep12_mean": float(np.mean([r["ep12_acc"] for r in runs_by_mode[m]])),
            "peak_mean": float(np.mean([r["peak_acc"] for r in runs_by_mode[m]])),
            "peak_std": float(np.std([r["peak_acc"] for r in runs_by_mode[m]], ddof=0)),
            "final_mean": float(np.mean([r["final_acc"] for r in runs_by_mode[m]])),
            "final_std": float(np.std([r["final_acc"] for r in runs_by_mode[m]], ddof=0)),
            "cos_final_mean": np.array([r["cos_history"][-1] for r in runs_by_mode[m]]).mean(axis=0).tolist(),
            "drift_rel_pct_final_mean": (np.array([r["b_drift_rel_history"][-1] for r in runs_by_mode[m]]).mean(axis=0) * 100.0).tolist(),
            "erank_final_mean": np.array([r["b_erank_history"][-1] for r in runs_by_mode[m]]).mean(axis=0).tolist(),
        }
        for m in modes
    }
    del X_tr, y_tr, X_te, y_te
    gc.collect()
    return {
        "config": {"epochs": 15, "batch_size": 160, "n_train": 8156, "n_test": 2264, "lr_cos": "0.009->1e-3", "cov_eta_B0": 0.35, "anneal": 0.90, "anchor_cov": 3e-4},
        "runs": runs_by_mode,
        "stats": stats_out,
        "paired_final_cov_vs_dfa_fair": _paired_summary([r["final_acc"] for r in runs_by_mode["ddr_v4_cov"]], [r["final_acc"] for r in runs_by_mode["dfa_fair"]]),
        "paired_final_cov_vs_ddr_v4": _paired_summary([r["final_acc"] for r in runs_by_mode["ddr_v4_cov"]], [r["final_acc"] for r in runs_by_mode["ddr_v4"]]),
        "paired_final_cov_vs_sym_eprop": _paired_summary([r["final_acc"] for r in runs_by_mode["ddr_v4_cov"]], [r["final_acc"] for r in runs_by_mode["sym_eprop"]]),
        "paired_ep12_cov_vs_dfa_fair": _paired_summary([r["ep12_acc"] for r in runs_by_mode["ddr_v4_cov"]], [r["ep12_acc"] for r in runs_by_mode["dfa_fair"]]),
    }


def _summarize_track_runs(runs_by_mode: dict[str, list[dict[str, Any]]], modes: list[str]) -> dict[str, Any]:
    """Compute ddof=0 summary stats across 5 paired seeds for Track E controls."""
    stats_out: dict[str, Any] = {}
    for m in modes:
        runs = runs_by_mode[m]
        item: dict[str, Any] = {
            "peak_mean": float(np.mean([r["peak_acc"] for r in runs])),
            "peak_std": float(np.std([r["peak_acc"] for r in runs], ddof=0)),
            "final_mean": float(np.mean([r["final_acc"] for r in runs])),
            "final_std": float(np.std([r["final_acc"] for r in runs], ddof=0)),
            "cos_final_mean": np.array([r["cos_history"][-1] for r in runs]).mean(axis=0).tolist(),
            "drift_rel_pct_final_mean": (np.array([r["b_drift_rel_history"][-1] for r in runs]).mean(axis=0) * 100.0).tolist(),
            "erank_final_mean": np.array([r["b_erank_history"][-1] for r in runs]).mean(axis=0).tolist(),
        }
        if "ep4_acc" in runs[0]:
            item["ep4_mean"] = float(np.mean([r["ep4_acc"] for r in runs]))
            item["ep4_std"] = float(np.std([r["ep4_acc"] for r in runs], ddof=0))
        if "ep12_acc" in runs[0]:
            item["ep12_mean"] = float(np.mean([r["ep12_acc"] for r in runs]))
        stats_out[m] = item
    return stats_out


def run_track_e_controls(seeds: list[int], base_payload: dict[str, Any], download: bool = False, legacy_no_gen: bool = False) -> dict[str, Any]:
    """Track E: Matched-hyperparameter error-only (ddr_v4_matched) and pure-covariant (ddr_cov_only) controls."""
    print("\n" + "=" * 78)
    print("TRACK E: MATCHED-HYPERPARAMETER ERROR CONTROLS & PURE-COVARIANT ABLATION")
    print("=" * 78)

    suite_specs: list[dict[str, Any]] = [
        {
            "key": "scfd",
            "payload_key": "track_c_scfd",
            "title": "SCFD Matched Controls (eta_B0=0.15, anneal=0.85, oja=True, lam=3e-4)",
            "model_kw": {"n_in": 70, "hidden_dims": (128, 64), "n_out": 20, "alpha": 0.90, "threshold_lr": 0.0, "feedback_radius": 0.12, "max_rec_norm": 2.5, "use_leaky_readout": True, "rec_init_scale": 0.25},
            "lr": 0.012,
            "epochs": 12,
            "batch_size": 64,
            "decision_start": 18,
            "eta0": 0.15,
            "anneal": 0.85,
            "anchor": 3e-4,
            "oja": True,
            "use_readout_trace": True,
            "gate_steepness": 1.1,
            "cosine_lr": False,
        },
        {
            "key": "mnist",
            "payload_key": "track_b_mnist",
            "title": "Temporal MNIST Matched Controls (eta_B0=0.08, anneal=0.75, oja=True, lam=3e-4)",
            "model_kw": {"n_in": 196, "hidden_dims": (128, 96, 64), "n_out": 10, "alpha": 0.90, "threshold_lr": 0.0, "feedback_radius": 0.12, "max_rec_norm": 2.5, "use_leaky_readout": True, "rec_init_scale": 0.25},
            "lr": 0.010,
            "epochs": 8,
            "batch_size": 64,
            "decision_start": 11,
            "eta0": 0.08,
            "anneal": 0.75,
            "anchor": 3e-4,
            "oja": True,
            "use_readout_trace": False,
            "gate_steepness": 1.2,
            "cosine_lr": False,
        },
        {
            "key": "real_shd",
            "payload_key": "track_d_real_shd",
            "title": "Official Real SHD Matched Controls (eta_B0=0.35, anneal=0.90, oja=True, lam=3e-4)",
            "model_kw": {"n_in": 140, "hidden_dims": (128, 64), "n_out": 20, "alpha": 0.90, "threshold_lr": 0.002, "feedback_radius": 0.35, "max_rec_norm": 2.5, "use_leaky_readout": True, "rec_init_scale": 0.35},
            "lr": 0.009,
            "epochs": 15,
            "batch_size": 160,
            "decision_start": 20,
            "eta0": 0.35,
            "anneal": 0.90,
            "anchor": 3e-4,
            "oja": True,
            "use_readout_trace": True,
            "gate_steepness": 1.2,
            "cosine_lr": True,
        },
    ]

    ctrl_modes = ["ddr_v4_matched", "ddr_cov_only"]
    results_out: dict[str, Any] = {}

    for spec in suite_specs:
        skey = spec["key"]
        print(f"\n--- {spec['title']} ---")
        if skey == "mnist":
            tr_raw, te_raw = get_mnist_loaders(train_samples=3200, test_samples=2000, batch_size=64, download=download)
            train_images = [(imgs.clone(), tgts.clone()) for imgs, tgts in tr_raw]
            flat_imgs = torch.cat([x for x, _ in train_images], dim=0)
            flat_tgts = torch.cat([y for _, y in train_images], dim=0)
            test_gen = torch.Generator().manual_seed(2026)
            test_batches = [(encode_progressive_temporal_mnist(imgs, num_steps=16, generator=test_gen), tgts.clone()) for imgs, tgts in te_raw]
        elif skey == "scfd":
            X_tr, y_tr = generate_cochlear_shd_digits(n_samples=1600, num_steps=25, n_channels=70, n_classes=20, seed=10, split="train")
            X_te, y_te = generate_cochlear_shd_digits(n_samples=400, num_steps=25, n_channels=70, n_classes=20, seed=20, split="test")
        else:
            X_tr, y_tr = load_shd_split(split="train", num_steps=30, n_channels=140, count_mode="log1p")
            X_te, y_te = load_shd_split(split="test", num_steps=30, n_channels=140, count_mode="log1p")

        runs_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in ctrl_modes}
        for mode in ctrl_modes:
            for seed in seeds:
                _seed_everything(seed)
                model = DDRv4RecurrentSNN(**spec["model_kw"], seed=seed)
                ref_bs = extract_feedback_tensors(model, mode="ddr")
                optimizer = torch.optim.Adam(model.parameters(), lr=spec["lr"])
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=spec["epochs"], eta_min=1e-3) if spec["cosine_lr"] else None
                if skey == "mnist":
                    gen = torch.Generator().manual_seed(seed)
                    loader = DataLoader(TensorDataset(flat_imgs, flat_tgts), batch_size=spec["batch_size"], shuffle=True, generator=gen)
                elif legacy_no_gen:
                    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=spec["batch_size"], shuffle=True)
                else:
                    gen = torch.Generator().manual_seed(seed)
                    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=spec["batch_size"], shuffle=True, generator=gen)

                acc_hist: list[float] = []
                cos_hist: list[list[float]] = []
                drift_rel_hist: list[list[float]] = []
                erank_hist: list[list[float]] = []
                cond_hist: list[list[float]] = []

                for ep in range(1, spec["epochs"] + 1):
                    eta_ep = spec["eta0"] * (spec["anneal"] ** (ep - 1))
                    kwargs = _step_kwargs_for_mode(
                        mode,
                        spec["decision_start"],
                        eta_ep=eta_ep,
                        oja_v4=spec["oja"],
                        anchor_v4=spec["anchor"],
                        use_readout_trace_v4=spec["use_readout_trace"],
                        gate_steepness=spec["gate_steepness"],
                        cov_weight=1.0,
                        anchor_cov=spec["anchor"],
                    )
                    for xb, yb in loader:
                        if skey == "mnist":
                            xb = encode_progressive_temporal_mnist(xb, num_steps=16)
                        model.local_train_step(xb, yb, optimizer, **kwargs)
                    if scheduler is not None:
                        scheduler.step()

                    if skey == "mnist":
                        c_tot, n_tot = 0.0, 0
                        for sx, sy in test_batches:
                            bs = int(sy.shape[0])
                            c_tot += model.evaluate(sx, sy, decision_start=spec["decision_start"]) * bs
                            n_tot += bs
                        acc_hist.append(float((c_tot / max(1, n_tot)) * 100.0))
                    else:
                        acc_hist.append(model.evaluate(X_te, y_te, decision_start=spec["decision_start"]) * 100.0)
                    cos_hist.append(measure_cosines(model, mode))
                    diag = svd_feedback_diagnostics(model, mode="ddr", ref_bs=ref_bs)
                    drift_rel_hist.append([float(x) for x in diag["drift_rel"]])
                    erank_hist.append([float(x) for x in diag["erank"]])
                    cond_hist.append([float(x) for x in diag["cond"]])

                rec: dict[str, Any] = {
                    "seed": seed,
                    "mode": mode,
                    "peak_acc": float(max(acc_hist)),
                    "final_acc": float(acc_hist[-1]),
                    "acc_history": acc_hist,
                    "cos_history": cos_hist,
                    "b_drift_rel_history": drift_rel_hist,
                    "b_erank_history": erank_hist,
                    "b_cond_history": cond_hist,
                }
                if len(acc_hist) >= 4:
                    rec["ep4_acc"] = float(acc_hist[3])
                if len(acc_hist) >= 12:
                    rec["ep12_acc"] = float(acc_hist[11])
                runs_by_mode[mode].append(rec)
                del model, optimizer, scheduler, loader
                gc.collect()

            runs = runs_by_mode[mode]
            cos_f = np.array([r["cos_history"][-1] for r in runs]).mean(axis=0)
            dr_f = np.array([r["b_drift_rel_history"][-1] for r in runs]).mean(axis=0) * 100.0
            er_f = np.array([r["b_erank_history"][-1] for r in runs]).mean(axis=0)
            print(
                f"  {mode:<14} | peak={np.mean([r['peak_acc'] for r in runs]):5.2f}%+/-{np.std([r['peak_acc'] for r in runs], ddof=0):4.2f}% | "
                f"fin={np.mean([r['final_acc'] for r in runs]):5.2f}%+/-{np.std([r['final_acc'] for r in runs], ddof=0):4.2f}% | "
                f"cos={np.round(cos_f, 3).tolist()} | drift%={np.round(dr_f, 2).tolist()} | erank={np.round(er_f, 2).tolist()}"
            )

        stats_out = _summarize_track_runs(runs_by_mode, ctrl_modes)
        cov_full_runs = base_payload[spec["payload_key"]]["runs"]["ddr_v4_cov"]
        matched_runs = runs_by_mode["ddr_v4_matched"]
        cov_only_runs = runs_by_mode["ddr_cov_only"]

        suite_out: dict[str, Any] = {
            "config": {k: spec[k] for k in ["eta0", "anneal", "anchor", "oja", "use_readout_trace", "gate_steepness", "epochs", "batch_size"]},
            "runs": runs_by_mode,
            "stats": stats_out,
            "paired_final_cov_full_vs_matched": _paired_summary([r["final_acc"] for r in cov_full_runs], [r["final_acc"] for r in matched_runs]),
            "paired_final_cov_only_vs_matched": _paired_summary([r["final_acc"] for r in cov_only_runs], [r["final_acc"] for r in matched_runs]),
            "paired_final_cov_full_vs_cov_only": _paired_summary([r["final_acc"] for r in cov_full_runs], [r["final_acc"] for r in cov_only_runs]),
            "paired_peak_cov_full_vs_matched": _paired_summary([r["peak_acc"] for r in cov_full_runs], [r["peak_acc"] for r in matched_runs]),
        }
        if skey == "scfd":
            suite_out["paired_ep4_cov_full_vs_matched"] = _paired_summary([r["ep4_acc"] for r in cov_full_runs], [r["ep4_acc"] for r in matched_runs])
        results_out[skey] = suite_out

        if skey == "mnist":
            del tr_raw, te_raw, train_images, flat_imgs, flat_tgts, test_batches
        else:
            del X_tr, y_tr, X_te, y_te
        gc.collect()

    return results_out


def render_plot(out_dir: Path, payload: dict[str, Any]) -> None:
    """Render 4-panel publication benchmark figure comparing covariant DDR across all 4 suites."""
    rc = {
        "font.size": 10.8,
        "axes.titlesize": 11.4,
        "axes.labelsize": 10.6,
        "xtick.labelsize": 9.6,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 8.6,
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.2))
        styles = {
            "dfa_fair": ("#2ca02c", "--", "DFA Fair (Fixed B)"),
            "ddr_v4": ("#1f77b4", "-.", "DDR v4 (Error-Only)"),
            "ddr_v4_cov": ("#ff7f0e", "-", "DDR v4-Cov [Ours]"),
            "sym_eprop": ("#9467bd", ":", "WT-DFA (Sym. Transport)"),
        }

        # Panel A: Held-out Temporal XOR (L=4, L=5) Ep-to-95% & Mean Layer Alignment cos
        ax = axes[0, 0]
        ta = payload["track_a_xor"]["depths"]
        m_a = ["dfa_fair", "ddr_v4", "ddr_v4_cov"]
        x_pos = np.arange(2)
        w = 0.25
        for idx, m in enumerate(m_a):
            col, _, lbl = styles[m]
            ep95 = [ta[str(d)]["stats"][m]["mean_transition_epoch"] for d in (4, 5)]
            std95 = [ta[str(d)]["stats"][m]["std_transition_epoch"] for d in (4, 5)]
            cos_a = [ta[str(d)]["stats"][m]["final_cos_all_layers_mean"] for d in (4, 5)]
            bars = ax.bar(x_pos + (idx - 1) * w, ep95, w, yerr=std95, capsize=4, color=col, alpha=0.88, label=lbl)
            for b, e, c in zip(bars, std95, cos_a):
                ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + e + 0.4, f"{b.get_height():.1f}ep\nc={c:+.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["XOR L=4 (4 hidden, 5/5=100%)", "XOR L=5 (5 hidden, 5/5=100%)"], fontsize=9.8)
        ax.set_ylabel("Epochs to >=95% & Layer cos", fontsize=10.5)
        ax.set_ylim(0, 29.0)
        ax.set_title("A. Deep Temporal XOR (L=4,5): Speed & Alignment (N=5)", fontsize=11.2, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper left", fontsize=8.8)

        # Panel B: Sequential Temporal MNIST (L=3, 8 epochs)
        ax = axes[0, 1]
        tb = payload["track_b_mnist"]
        ep_b = np.arange(1, 9)
        for m in m_a:
            col, ls, lbl = styles[m]
            curves = np.array([r["test_acc_history"] for r in tb["runs"][m]], dtype=np.float64)
            mc, sc = curves.mean(axis=0), curves.std(axis=0)
            c1 = tb["stats"][m]["cos_final_mean"][0]
            ax.plot(ep_b, mc, color=col, linestyle=ls, lw=2.5, label=f"{lbl} ({mc[-1]:.2f}%, c1={c1:+.2f})")
            ax.fill_between(ep_b, mc - sc, mc + sc, color=col, alpha=0.14)
        p_mnist = tb["paired_final_cov_vs_dfa_fair"]["p_value"]
        ax.set_xlabel("Epoch", fontsize=10.5)
        ax.set_ylabel("Temporal MNIST Test Acc. (%)", fontsize=10.5)
        ax.set_xticks(ep_b)
        ax.set_ylim(8, 89)
        ax.set_title(f"B. Temporal MNIST (L=3, vs DFA Fair p_raw={p_mnist:.3f})", fontsize=11.2, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.6)

        # Panel C: 20-Class SCFD (L=2, 12 epochs)
        ax = axes[1, 0]
        tc = payload["track_c_scfd"]
        ep_c = np.arange(1, 13)
        for m in m_a:
            col, ls, lbl = styles[m]
            curves = np.array([r["test_acc_history"] for r in tc["runs"][m]], dtype=np.float64)
            mc, sc = curves.mean(axis=0), curves.std(axis=0)
            ep4_m = tc["stats"][m]["ep4_mean"]
            c1 = tc["stats"][m]["cos_final_mean"][0]
            ax.plot(ep_c, mc, color=col, linestyle=ls, lw=2.5, label=f"{lbl} (E4:{ep4_m:.1f}%, Fin:{mc[-1]:.1f}%, c1={c1:+.2f})")
            ax.fill_between(ep_c, mc - sc, mc + sc, color=col, alpha=0.14)
        p_scfd = tc["paired_final_cov_vs_dfa_fair"]["p_value"]
        ax.set_xlabel("Epoch", fontsize=10.5)
        ax.set_ylabel("20-Class SCFD Test Acc. (%)", fontsize=10.5)
        ax.set_xticks([1, 4, 8, 12])
        ax.set_ylim(5, 102)
        ax.set_title(f"C. 20-Class SCFD (L=2, Final vs DFA Fair p_raw={p_scfd:.2e})", fontsize=11.2, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.3)

        # Panel D: Official Real SHD (L=2, 15 epochs)
        ax = axes[1, 1]
        td = payload["track_d_real_shd"]
        ep_d = np.arange(1, 16)
        for m in ["sym_eprop", "ddr_v4_cov", "ddr_v4", "dfa_fair"]:
            col, ls, lbl = styles[m]
            curves = np.array([r["acc_history"] for r in td["runs"][m]], dtype=np.float64)
            mc, sc = curves.mean(axis=0), curves.std(axis=0)
            c1, c2 = td["stats"][m]["cos_final_mean"]
            tag = "WT cos=1.00" if m == "sym_eprop" else f"cos={c1:+.2f}/{c2:+.2f}"
            ax.plot(ep_d, mc, color=col, linestyle=ls, lw=2.5, label=f"{lbl} ({mc[-1]:.2f}%, {tag})")
            ax.fill_between(ep_d, mc - sc, mc + sc, color=col, alpha=0.14)
        p_shd = td["paired_final_cov_vs_dfa_fair"]["p_value"]
        ax.set_xlabel("Epoch", fontsize=10.5)
        ax.set_ylabel("Official Real SHD Test Acc. (%)", fontsize=10.5)
        ax.set_xticks([1, 4, 8, 12, 15])
        ax.set_ylim(0, 75)
        ax.set_title(f"D. Real SHD (8,156/2,264, vs DFA Fair p_raw={p_shd:.2e})", fontsize=11.2, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.3)

        plt.suptitle("Project 9.8: Spike-Covariant DDR (DDR v4-Cov) Across All Four Phase 1 Suites (N=5)", fontsize=12.6, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plot_path = out_dir / "covariant_ddr_benchmark.png"
        plt.savefig(plot_path, dpi=240, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved figure: {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 9.8: Spike-Covariant DDR Full 5-Seed Evaluation")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figure from saved results_9_8_covariant.json")
    parser.add_argument("--controls-only", action="store_true", help="Run Track E matched controls & pure-covariant ablation and merge into results_9_8_covariant.json")
    parser.add_argument("--refresh-de-seeded", action="store_true", help="Re-run Track D (Real SHD) and Track E controls under generator=gen and recompute Holm p-values")
    parser.add_argument("--download", action="store_true", help="Download MNIST dataset if missing locally")
    parser.add_argument("--legacy-no-gen", action="store_true", help="Replay Track D/E without explicit DataLoader generator (matching 11/15/2026 archived logs)")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "results_9_8_covariant.json"
    if args.plot_only:
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        render_plot(out_dir, payload)
        return

    if args.refresh_de_seeded:
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        t_d = time.time()
        payload["track_d_real_shd"] = run_track_d_real_shd(SEEDS, legacy_no_gen=False)
        d_elapsed = time.time() - t_d
        raw_p = dict(payload["confirmatory_p_values_raw"])
        raw_p["real_shd_final"] = payload["track_d_real_shd"]["paired_final_cov_vs_dfa_fair"]["p_value"]
        raw_p["real_shd_vs_v4"] = payload["track_d_real_shd"]["paired_final_cov_vs_ddr_v4"]["p_value"]
        payload["confirmatory_p_values_raw"] = raw_p
        payload["confirmatory_p_values_holm"] = holm_bonferroni(raw_p)
        payload["track_d_seeded_elapsed_seconds"] = d_elapsed
        t_ctrl = time.time()
        payload["track_e_controls"] = run_track_e_controls(SEEDS, payload, download=args.download, legacy_no_gen=False)
        payload["track_e_elapsed_seconds"] = time.time() - t_ctrl
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[OK] Refreshed Track D & Track E with generator=gen: {json_path} (D={d_elapsed:.1f}s, E={payload['track_e_elapsed_seconds']:.1f}s)")
        render_plot(out_dir, payload)
        return

    if args.controls_only:
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        t_ctrl = time.time()
        payload["track_e_controls"] = run_track_e_controls(SEEDS, payload, download=args.download, legacy_no_gen=args.legacy_no_gen)
        payload["track_e_elapsed_seconds"] = time.time() - t_ctrl
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[OK] Updated JSON with Track E controls: {json_path} ({payload['track_e_elapsed_seconds']:.1f}s)")
        render_plot(out_dir, payload)
        return

    t0 = time.time()
    track_a = run_track_a_xor(SEEDS)
    track_b = run_track_b_mnist(SEEDS, download=args.download)
    track_c = run_track_c_scfd(SEEDS)
    track_d = run_track_d_real_shd(SEEDS, legacy_no_gen=args.legacy_no_gen)

    raw_p = {
        "xor_l4_cos": track_a["depths"]["4"]["paired_cos_cov_vs_dfa_fair"]["p_value"],
        "xor_l5_cos": track_a["depths"]["5"]["paired_cos_cov_vs_dfa_fair"]["p_value"],
        "mnist_final": track_b["paired_final_cov_vs_dfa_fair"]["p_value"],
        "scfd_ep4": track_c["paired_ep4_cov_vs_dfa_fair"]["p_value"],
        "scfd_final": track_c["paired_final_cov_vs_dfa_fair"]["p_value"],
        "real_shd_final": track_d["paired_final_cov_vs_dfa_fair"]["p_value"],
        "real_shd_vs_v4": track_d["paired_final_cov_vs_ddr_v4"]["p_value"],
    }
    holm_p = holm_bonferroni(raw_p)

    elapsed = time.time() - t0
    print("\n" + "=" * 78)
    print(f"PROJECT 9.8 COMPLETE ({elapsed:.1f}s) — HOLM-BONFERRONI CORRECTED SUMMARY")
    print("=" * 78)
    for k, rp in raw_p.items():
        print(f"  {k:<18}: raw p = {rp:.4e} | Holm-Bonferroni p = {holm_p[k]:.4e}")

    payload = {
        "seeds": SEEDS,
        "ddof": 0,
        "cov_beta": 0.80,
        "elapsed_seconds": elapsed,
        "track_a_xor": track_a,
        "track_b_mnist": track_b,
        "track_c_scfd": track_c,
        "track_d_real_shd": track_d,
        "confirmatory_p_values_raw": raw_p,
        "confirmatory_p_values_holm": holm_p,
    }
    payload["track_e_controls"] = run_track_e_controls(SEEDS, payload, download=args.download, legacy_no_gen=args.legacy_no_gen)
    payload["track_e_elapsed_seconds"] = time.time() - (t0 + elapsed)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[OK] Saved JSON: {json_path}")
    render_plot(out_dir, payload)


if __name__ == "__main__":
    main()
