"""
Project 9.10: Causal Centering, Pure Binary Inputs, and Sequence Baselines
==========================================================================
Evaluates three controlled 5-seed questions (N=5, ddof=0):
  Track F: Online single-sample / cross-sample-free causal centering (`tonic` &
           `uncentered`) vs. mini-batch centering on SCFD (B=64 and literal B=1
           single-sample online streaming) and Official Real SHD (B=160).
  Track G: Official Real SHD representation audit comparing pure binary spikes
           (`count_mode="binary"`) with per-utterance `t/t_max` vs. fixed 1.0 s
           global timeline (`time_scale=1.0`, preserving utterance duration).
  Track H: Empirical Real SHD baselines: threshold-matched BPTT (`threshold_lr=0.002`),
           extended 30-ep unconstrained BPTT (`max_rec_norm=0.0`), greedy DECOLLE
           (Kaiser et al., 2020), and 2-phase Weight Mirroring (Akrout et al., 2019).
"""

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
    SurrogateSpike,
    extract_feedback_tensors,
    generate_cochlear_shd_digits,
    load_shd_split,
    paired_significance,
    row_normalize,
    svd_feedback_diagnostics,
)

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


def _measure_cosines(model: DDRv4RecurrentSNN, mode: str = "ddr") -> list[float]:
    if mode == "sym_eprop":
        return [1.0 for _ in range(model.depth)]
    if mode in {"bptt", "decolle"}:
        return [0.0 for _ in range(model.depth)]
    cos_list: list[float] = []
    w_eff = model.w_out.detach()
    Bs = model._get_buffer_list("B")
    for idx in range(model.depth - 1, -1, -1):
        cos_val = F.cosine_similarity(Bs[idx].flatten(), w_eff.t().flatten(), dim=0).item()
        cos_list.append(float(cos_val))
        if idx > 0:
            w_eff = w_eff @ model.w_ff[idx].detach()
    cos_list.reverse()
    return cos_list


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
        stats_out[m] = item
    return stats_out


def _run_scfd_mode(
    mode: str,
    seeds: list[int],
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    *,
    batch_size: int,
    epochs: int,
    lr: float,
    eta_B0: float,
    adapt_B: bool,
    feedback_mode: str,
    cov_weight: float,
    centering_mode: str,
) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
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
        diag_mode = "dfa" if feedback_mode == "dfa" else "ddr"
        ref_bs = extract_feedback_tensors(model, mode=diag_mode)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        gen = torch.Generator().manual_seed(seed)
        loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True, generator=gen)

        acc_hist: list[float] = []
        cos_hist: list[list[float]] = []
        drift_hist: list[list[float]] = []
        erank_hist: list[list[float]] = []
        for ep in range(1, epochs + 1):
            eta_ep = eta_B0 * (0.85 ** (ep - 1)) if adapt_B else 0.0
            for xb, yb in loader:
                model.local_train_step(
                    xb,
                    yb,
                    optimizer,
                    decision_start=18,
                    eta_B=eta_ep,
                    beta=0.85,
                    beta_ap=0.92,
                    adapt_B=adapt_B,
                    gate_mode="v4",
                    oja_decorrelate=adapt_B,
                    anchor_decay=3e-4 if adapt_B else 0.0,
                    epsi_decay=0.0,
                    use_readout_trace=True,
                    depth_scale_lr=True,
                    gate_steepness=1.1,
                    feedback_mode=feedback_mode,
                    cov_weight=cov_weight,
                    cov_beta=0.80,
                    err_b_weight=1.0,
                    cov_centering_mode=centering_mode,
                    tonic_beta=0.96,
                )
            acc = model.evaluate(X_te, y_te, decision_start=18) * 100.0
            acc_hist.append(float(acc))
            cos_hist.append(_measure_cosines(model, diag_mode))
            diag = svd_feedback_diagnostics(model, mode=diag_mode, ref_bs=ref_bs)
            drift_hist.append([float(x) for x in diag["drift_rel"]])
            erank_hist.append([float(x) for x in diag["erank"]])

        item: dict[str, Any] = {
            "seed": seed,
            "mode": mode,
            "ep1_acc": float(acc_hist[0]),
            "peak_acc": float(max(acc_hist)),
            "final_acc": float(acc_hist[-1]),
            "test_acc_history": acc_hist,
            "cos_history": cos_hist,
            "b_drift_rel_history": drift_hist,
            "b_erank_history": erank_hist,
        }
        if epochs >= 4:
            item["ep4_acc"] = float(acc_hist[3])
        runs.append(item)
        del model, optimizer, loader
        gc.collect()
    return runs


def run_track_f_centering(seeds: list[int], ref_98: dict[str, Any] | None) -> dict[str, Any]:
    """Track F: Cross-sample-free tonic/uncentered centering on SCFD (B=64 & literal B=1) and Real SHD."""
    print("\n" + "=" * 78)
    print("TRACK F: SINGLE-SAMPLE / TONIC CENTERING (SCFD B=64, LITERAL B=1, REAL SHD)")
    print("=" * 78)
    t0 = time.time()

    X_tr, y_tr = generate_cochlear_shd_digits(n_samples=1600, num_steps=25, n_channels=70, n_classes=20, seed=10, split="train")
    X_te, y_te = generate_cochlear_shd_digits(n_samples=400, num_steps=25, n_channels=70, n_classes=20, seed=20, split="test")

    # F1: Matched SCFD B=64 (12 epochs)
    torch.set_num_threads(4)
    f1_specs = [
        ("cov_batch", "batch"),
        ("cov_tonic", "tonic"),
        ("cov_uncentered", "uncentered"),
    ]
    f1_runs: dict[str, list[dict[str, Any]]] = {}
    for m, ctr in f1_specs:
        f1_runs[m] = _run_scfd_mode(
            m,
            seeds,
            X_tr,
            y_tr,
            X_te,
            y_te,
            batch_size=64,
            epochs=12,
            lr=0.012,
            eta_B0=0.15,
            adapt_B=True,
            feedback_mode="ddr",
            cov_weight=1.0,
            centering_mode=ctr,
        )
        fin = [r["final_acc"] for r in f1_runs[m]]
        print(f"  [F1 SCFD B=64] {m:<15} | fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}%")

    f1_modes = [m for m, _ in f1_specs]
    f1_stats = _summarize_runs(f1_runs, f1_modes)
    f1_paired: dict[str, Any] = {
        "tonic_vs_batch_final": _paired_summary(
            [r["final_acc"] for r in f1_runs["cov_tonic"]],
            [r["final_acc"] for r in f1_runs["cov_batch"]],
        ),
        "uncentered_vs_batch_final": _paired_summary(
            [r["final_acc"] for r in f1_runs["cov_uncentered"]],
            [r["final_acc"] for r in f1_runs["cov_batch"]],
        ),
    }
    if ref_98 is not None and "track_c_scfd" in ref_98:
        dfa_fin = [r["final_acc"] for r in ref_98["track_c_scfd"]["runs"]["dfa_fair"]]
        f1_paired["tonic_vs_dfa_fair_98_final"] = _paired_summary(
            [r["final_acc"] for r in f1_runs["cov_tonic"]],
            dfa_fin,
        )

    # F2: Literal B=1 streaming (batch_size=1, 6 epochs = 9,600 single-sample updates/seed)
    torch.set_num_threads(1)
    f2_runs: dict[str, list[dict[str, Any]]] = {
        "dfa_fair_b1": _run_scfd_mode(
            "dfa_fair_b1",
            seeds,
            X_tr,
            y_tr,
            X_te,
            y_te,
            batch_size=1,
            epochs=6,
            lr=0.002,
            eta_B0=0.0,
            adapt_B=False,
            feedback_mode="dfa",
            cov_weight=0.0,
            centering_mode="batch",
        ),
        "cov_tonic_b1": _run_scfd_mode(
            "cov_tonic_b1",
            seeds,
            X_tr,
            y_tr,
            X_te,
            y_te,
            batch_size=1,
            epochs=6,
            lr=0.002,
            eta_B0=0.025,
            adapt_B=True,
            feedback_mode="ddr",
            cov_weight=1.0,
            centering_mode="tonic",
        ),
    }
    for m in ("dfa_fair_b1", "cov_tonic_b1"):
        ep1 = [r["ep1_acc"] for r in f2_runs[m]]
        fin = [r["final_acc"] for r in f2_runs[m]]
        print(
            f"  [F2 SCFD B=1 ] {m:<15} | ep1={np.mean(ep1):5.2f}%+/-{np.std(ep1, ddof=0):4.2f}% | "
            f"fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}%"
        )
    f2_stats = _summarize_runs(f2_runs, ["dfa_fair_b1", "cov_tonic_b1"])
    f2_paired = {
        "tonic_b1_vs_dfa_b1_ep1": _paired_summary(
            [r["ep1_acc"] for r in f2_runs["cov_tonic_b1"]],
            [r["ep1_acc"] for r in f2_runs["dfa_fair_b1"]],
        ),
        "tonic_b1_vs_dfa_b1_final": _paired_summary(
            [r["final_acc"] for r in f2_runs["cov_tonic_b1"]],
            [r["final_acc"] for r in f2_runs["dfa_fair_b1"]],
        ),
    }
    del X_tr, y_tr, X_te, y_te
    gc.collect()

    # F3: Real SHD cross-sample-free tonic & uncentered (15 epochs)
    torch.set_num_threads(4)
    X_shd_tr, y_shd_tr = load_shd_split("train", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    X_shd_te, y_shd_te = load_shd_split("test", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)

    f3_runs: dict[str, list[dict[str, Any]]] = {"cov_tonic": [], "cov_uncentered": []}
    for m, ctr in [("cov_tonic", "tonic"), ("cov_uncentered", "uncentered")]:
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
            ref_bs = extract_feedback_tensors(model, mode="ddr")
            opt = torch.optim.Adam(model.parameters(), lr=0.009)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15, eta_min=1e-3)
            gen = torch.Generator().manual_seed(seed)
            loader = DataLoader(TensorDataset(X_shd_tr, y_shd_tr), batch_size=160, shuffle=True, generator=gen)

            acc_hist: list[float] = []
            cos_hist: list[list[float]] = []
            drift_hist: list[list[float]] = []
            erank_hist: list[list[float]] = []
            for ep in range(1, 16):
                eta_ep = 0.35 * (0.90 ** (ep - 1))
                for xb, yb in loader:
                    model.local_train_step(
                        xb,
                        yb,
                        opt,
                        decision_start=20,
                        eta_B=eta_ep,
                        beta=0.85,
                        beta_ap=0.92,
                        adapt_B=True,
                        gate_mode="v4",
                        oja_decorrelate=True,
                        anchor_decay=3e-4,
                        epsi_decay=0.0,
                        use_readout_trace=True,
                        depth_scale_lr=True,
                        gate_steepness=1.2,
                        feedback_mode="ddr",
                        cov_weight=1.0,
                        cov_beta=0.80,
                        cov_centering_mode=ctr,
                        tonic_beta=0.96,
                    )
                sched.step()
                acc_hist.append(model.evaluate(X_shd_te, y_shd_te, decision_start=20) * 100.0)
                cos_hist.append(_measure_cosines(model, "ddr"))
                diag = svd_feedback_diagnostics(model, mode="ddr", ref_bs=ref_bs)
                drift_hist.append([float(x) for x in diag["drift_rel"]])
                erank_hist.append([float(x) for x in diag["erank"]])

            f3_runs[m].append(
                {
                    "seed": seed,
                    "mode": m,
                    "ep4_acc": float(acc_hist[3]),
                    "ep12_acc": float(acc_hist[11]),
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
        fin = [r["final_acc"] for r in f3_runs[m]]
        print(f"  [F3 SHD  zero] {m:<15} | fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}%")

    f3_stats = _summarize_runs(f3_runs, ["cov_tonic", "cov_uncentered"])
    f3_paired: dict[str, Any] = {}
    if ref_98 is not None and "track_d_real_shd" in ref_98:
        shd_dfa = [r["final_acc"] for r in ref_98["track_d_real_shd"]["runs"]["dfa_fair"]]
        shd_batch = [r["final_acc"] for r in ref_98["track_d_real_shd"]["runs"]["ddr_v4_cov"]]
        f3_paired["tonic_vs_dfa_fair_98"] = _paired_summary([r["final_acc"] for r in f3_runs["cov_tonic"]], shd_dfa)
        f3_paired["uncentered_vs_dfa_fair_98"] = _paired_summary([r["final_acc"] for r in f3_runs["cov_uncentered"]], shd_dfa)
        f3_paired["tonic_vs_batch_98"] = _paired_summary([r["final_acc"] for r in f3_runs["cov_tonic"]], shd_batch)
        f3_paired["uncentered_vs_batch_98"] = _paired_summary([r["final_acc"] for r in f3_runs["cov_uncentered"]], shd_batch)

    del X_shd_tr, y_shd_tr, X_shd_te, y_shd_te
    gc.collect()
    return {
        "elapsed_seconds": float(time.time() - t0),
        "f1_scfd_b64": {"runs": f1_runs, "stats": f1_stats, "paired": f1_paired},
        "f2_scfd_b1_stream": {"config": {"batch_size": 1, "epochs": 6, "lr": 0.002, "eta_B0": 0.025, "threads": 1}, "runs": f2_runs, "stats": f2_stats, "paired": f2_paired},
        "f3_real_shd_zero_batch": {"runs": f3_runs, "stats": f3_stats, "paired": f3_paired},
    }


def run_track_g_shd_repr(seeds: list[int]) -> dict[str, Any]:
    """Track G: Real SHD binary spikes with t/t_max vs. fixed 1.0s global timeline."""
    print("\n" + "=" * 78)
    print("TRACK G: OFFICIAL REAL SHD REPRESENTATION AUDIT (BINARY & FIXED 1.0s)")
    print("=" * 78)
    torch.set_num_threads(4)
    t0 = time.time()

    regimes = [
        ("binary_tmax", {"count_mode": "binary", "time_scale": None, "label": "Binary + t/t_max"}),
        ("binary_fixed_1s", {"count_mode": "binary", "time_scale": 1.0, "label": "Binary + Fixed 1.0s"}),
    ]
    modes = ["dfa_fair", "ddr_v4_cov", "sym_eprop"]
    out: dict[str, Any] = {"elapsed_seconds": 0.0, "regimes": {}}

    for rkey, rcfg in regimes:
        print(f"\n--- Regime: {rcfg['label']} ---")
        X_tr, y_tr = load_shd_split("train", num_steps=30, n_channels=140, count_mode=rcfg["count_mode"], time_scale=rcfg["time_scale"])
        X_te, y_te = load_shd_split("test", num_steps=30, n_channels=140, count_mode=rcfg["count_mode"], time_scale=rcfg["time_scale"])
        runs_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

        for mode in modes:
            diag_mode = "symmetric" if mode == "sym_eprop" else ("dfa" if mode == "dfa_fair" else "ddr")
            fb_mode = "symmetric" if mode == "sym_eprop" else ("dfa" if mode == "dfa_fair" else "ddr")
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
                ref_bs = extract_feedback_tensors(model, mode=diag_mode)
                opt = torch.optim.Adam(model.parameters(), lr=0.009)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15, eta_min=1e-3)
                gen = torch.Generator().manual_seed(seed)
                loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=160, shuffle=True, generator=gen)

                acc_hist: list[float] = []
                cos_hist: list[list[float]] = []
                drift_hist: list[list[float]] = []
                erank_hist: list[list[float]] = []
                for ep in range(1, 16):
                    eta_ep = 0.35 * (0.90 ** (ep - 1)) if mode == "ddr_v4_cov" else 0.0
                    for xb, yb in loader:
                        model.local_train_step(
                            xb,
                            yb,
                            opt,
                            decision_start=20,
                            eta_B=eta_ep,
                            beta=0.85,
                            beta_ap=0.92,
                            adapt_B=(mode == "ddr_v4_cov"),
                            gate_mode="v4",
                            oja_decorrelate=(mode == "ddr_v4_cov"),
                            anchor_decay=3e-4 if mode == "ddr_v4_cov" else 0.0,
                            epsi_decay=0.0,
                            use_readout_trace=True,
                            depth_scale_lr=True,
                            gate_steepness=1.2,
                            feedback_mode=fb_mode,
                            cov_weight=1.0 if mode == "ddr_v4_cov" else 0.0,
                            cov_beta=0.80,
                        )
                    sched.step()
                    acc_hist.append(model.evaluate(X_te, y_te, decision_start=20) * 100.0)
                    cos_hist.append(_measure_cosines(model, "sym_eprop" if mode == "sym_eprop" else diag_mode))
                    diag = svd_feedback_diagnostics(model, mode=diag_mode, ref_bs=ref_bs)
                    drift_hist.append([float(x) for x in diag["drift_rel"]])
                    erank_hist.append([float(x) for x in diag["erank"]])

                runs_by_mode[mode].append(
                    {
                        "seed": seed,
                        "mode": mode,
                        "ep4_acc": float(acc_hist[3]),
                        "ep12_acc": float(acc_hist[11]),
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
            fin = [r["final_acc"] for r in runs_by_mode[mode]]
            print(f"  {mode:<11} | fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}%")

        stats_r = _summarize_runs(runs_by_mode, modes)
        paired_r = {
            "cov_vs_dfa_fair": _paired_summary(
                [r["final_acc"] for r in runs_by_mode["ddr_v4_cov"]],
                [r["final_acc"] for r in runs_by_mode["dfa_fair"]],
            ),
            "cov_vs_sym_eprop": _paired_summary(
                [r["final_acc"] for r in runs_by_mode["ddr_v4_cov"]],
                [r["final_acc"] for r in runs_by_mode["sym_eprop"]],
            ),
        }
        out["regimes"][rkey] = {"config": rcfg, "runs": runs_by_mode, "stats": stats_r, "paired": paired_r}
        del X_tr, y_tr, X_te, y_te
        gc.collect()

    out["elapsed_seconds"] = float(time.time() - t0)
    return out


def _step_decolle_traces(
    model: DDRv4RecurrentSNN,
    opt: torch.optim.Optimizer,
    xb: torch.Tensor,
    yb: torch.Tensor,
    aux_heads: list[torch.Tensor],
    thrs: list[torch.Tensor],
) -> None:
    """Continuous trace-equipped DECOLLE update across all t in [0, T)."""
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
                e_aux = (torch.softmax(v_aux[idx], dim=1) - one_hot) / float(steps)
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


def run_track_h_competitors(seeds: list[int], ref_98: dict[str, Any] | None) -> dict[str, Any]:
    """Track H: Threshold-matched BPTT, 30-ep unconstrained BPTT, DECOLLE, and 2-phase Weight Mirroring on Real SHD."""
    print("\n" + "=" * 78)
    print("TRACK H: OFFICIAL REAL SHD COMPETITORS (BPTT THR/30EP, DECOLLE, WEIGHT MIRRORING)")
    print("=" * 78)
    torch.set_num_threads(4)
    t0 = time.time()

    X_tr, y_tr = load_shd_split("train", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    X_te, y_te = load_shd_split("test", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)

    modes = ["bptt_15ep_thr", "bptt_30ep_norho", "decolle", "decolle_traces", "weight_mirroring"]
    runs_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

    for mode in modes:
        epochs = 30 if mode == "bptt_30ep_norho" else 15
        for seed in seeds:
            _seed_everything(seed)
            max_rec = 0.0 if mode == "bptt_30ep_norho" else 2.5
            thr_lr = 0.002 if mode in {"bptt_15ep_thr", "decolle", "decolle_traces", "weight_mirroring"} else 0.0
            model = DDRv4RecurrentSNN(
                n_in=140,
                hidden_dims=(128, 64),
                n_out=20,
                alpha=0.90,
                threshold_lr=thr_lr,
                feedback_radius=0.35,
                max_rec_norm=max_rec,
                use_leaky_readout=True,
                rec_init_scale=0.35,
                seed=seed,
            )
            diag_mode = "ddr" if mode == "weight_mirroring" else "dfa"
            ref_bs = extract_feedback_tensors(model, mode=diag_mode)
            lr = 0.006 if mode.startswith("bptt") or mode.startswith("decolle") else 0.009
            eta_min = 5e-4 if mode == "bptt_30ep_norho" else 1e-3
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=eta_min)
            gen = torch.Generator().manual_seed(seed)
            loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=160, shuffle=True, generator=gen)

            aux_heads = (
                [torch.randn(20, h) / np.sqrt(h) for h in model.hidden_dims]
                if mode.startswith("decolle")
                else None
            )
            thrs = model._get_buffer_list("thr")
            Bs = model._get_buffer_list("B")

            acc_hist: list[float] = []
            cos_hist: list[list[float]] = []
            drift_hist: list[list[float]] = []
            erank_hist: list[list[float]] = []

            for ep in range(1, epochs + 1):
                eta_wm = 0.05 * (0.90 ** (ep - 1))
                for xb, yb in loader:
                    if mode in {"bptt_15ep_thr", "bptt_30ep_norho"}:
                        opt.zero_grad()
                        if thr_lr > 0.0:
                            out, rates = model(xb, differentiable=True, return_spike_rates=True)
                            logits = out[:, 20:, :].mean(dim=1)
                        else:
                            logits = model(xb, differentiable=True)[:, 20:, :].mean(dim=1)
                        loss = F.cross_entropy(logits, yb)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                        model.enforce_recurrent_bound()
                        if thr_lr > 0.0:
                            model.apply_threshold_homeostasis(rates)
                    elif mode == "decolle" and aux_heads is not None:
                        bsz, steps, _ = xb.shape
                        v = [torch.zeros(bsz, h) for h in model.hidden_dims]
                        z = [torch.zeros(bsz, h) for h in model.hidden_dims]
                        v_aux = [torch.zeros(bsz, 20) for _ in model.hidden_dims]
                        v_out = torch.zeros(bsz, 20)
                        sc_tot = [torch.zeros(h) for h in model.hidden_dims]
                        out_list = []
                        aux_lists = [[] for _ in model.hidden_dims]
                        opt.zero_grad()
                        for t in range(steps):
                            inp = xb[:, t, :]
                            for idx in range(model.depth):
                                cur = inp.detach() @ model.w_ff[idx].t() + z[idx].detach() @ model.w_rec[idx].t()
                                v[idx] = model.alpha * v[idx].detach() * (1.0 - z[idx].detach()) + cur
                                zn = SurrogateSpike.apply(v[idx] - thrs[idx])
                                z[idx] = zn
                                sc_tot[idx] = sc_tot[idx] + zn.detach().mean(dim=0)
                                v_aux[idx] = model.alpha * v_aux[idx].detach() + zn @ aux_heads[idx].t()
                                if t >= 20:
                                    aux_lists[idx].append(v_aux[idx])
                                inp = zn
                            v_out = model.alpha * v_out + z[-1].detach() @ model.w_out.t()
                            if t >= 20:
                                out_list.append(v_out)
                        loss = F.cross_entropy(torch.stack(out_list, dim=1).mean(dim=1), yb)
                        for idx in range(model.depth):
                            loss = loss + F.cross_entropy(torch.stack(aux_lists[idx], dim=1).mean(dim=1), yb)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                        model.enforce_recurrent_bound()
                        model.apply_threshold_homeostasis([s / steps for s in sc_tot])
                    elif mode == "decolle_traces" and aux_heads is not None:
                        _step_decolle_traces(model, opt, xb, yb, aux_heads, thrs)
                    else:  # weight_mirroring (2-phase Akrout et al.)
                        with torch.no_grad():
                            for idx in range(model.depth):
                                xi = torch.randn(xb.shape[0], model.hidden_dims[idx])
                                h_sig = xi
                                for nxt in range(idx + 1, model.depth):
                                    h_sig = F.relu(h_sig @ model.w_ff[nxt].t())
                                y_noise = h_sig @ model.w_out.t()
                                mirror_corr = (xi.t() @ y_noise) / xb.shape[0]
                                Bs[idx].copy_(row_normalize(0.9 * Bs[idx] + eta_wm * mirror_corr, model.feedback_radius))
                        model.local_train_step(
                            xb,
                            yb,
                            opt,
                            decision_start=20,
                            eta_B=0.0,
                            adapt_B=False,
                            gate_mode="v4",
                            use_readout_trace=True,
                            gate_steepness=1.2,
                            feedback_mode="dfa",
                        )
                sched.step()
                acc_hist.append(model.evaluate(X_te, y_te, decision_start=20) * 100.0)
                cos_hist.append(_measure_cosines(model, "ddr" if mode == "weight_mirroring" else mode))
                diag = svd_feedback_diagnostics(model, mode=diag_mode, ref_bs=ref_bs)
                drift_hist.append([float(x) for x in diag["drift_rel"]])
                erank_hist.append([float(x) for x in diag["erank"]])

            runs_by_mode[mode].append(
                {
                    "seed": seed,
                    "mode": mode,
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
        fin = [r["final_acc"] for r in runs_by_mode[mode]]
        print(f"  {mode:<17} | fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}%")

    stats_h = _summarize_runs(runs_by_mode, modes)
    paired_h: dict[str, Any] = {}
    if ref_98 is not None and "track_d_real_shd" in ref_98:
        cov_fin = [r["final_acc"] for r in ref_98["track_d_real_shd"]["runs"]["ddr_v4_cov"]]
        paired_h["cov98_vs_decolle"] = _paired_summary(cov_fin, [r["final_acc"] for r in runs_by_mode["decolle"]])
        if "decolle_traces" in runs_by_mode:
            paired_h["cov98_vs_decolle_traces"] = _paired_summary(cov_fin, [r["final_acc"] for r in runs_by_mode["decolle_traces"]])
        paired_h["cov98_vs_weight_mirroring"] = _paired_summary(cov_fin, [r["final_acc"] for r in runs_by_mode["weight_mirroring"]])
        paired_h["cov98_vs_bptt_thr"] = _paired_summary(cov_fin, [r["final_acc"] for r in runs_by_mode["bptt_15ep_thr"]])
        paired_h["cov98_vs_bptt_30ep"] = _paired_summary(cov_fin, [r["final_acc"] for r in runs_by_mode["bptt_30ep_norho"]])

    del X_tr, y_tr, X_te, y_te
    gc.collect()
    return {
        "elapsed_seconds": float(time.time() - t0),
        "runs": runs_by_mode,
        "stats": stats_h,
        "paired": paired_h,
    }


def run_decolle_traces_only(seeds: list[int], existing_h: dict[str, Any], ref_98: dict[str, Any] | None) -> dict[str, Any]:
    """Run strictly continuous trace-equipped DECOLLE on Real SHD and merge into Track H."""
    print("\n" + "=" * 78)
    print("TRACK H ADDENDUM: CONTINUOUS TRACE-EQUIPPED DECOLLE (P/Q TRACES, t=0..29)")
    print("=" * 78)
    torch.set_num_threads(4)
    t0 = time.time()
    X_tr, y_tr = load_shd_split("train", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)
    X_te, y_te = load_shd_split("test", num_steps=30, n_channels=140, count_mode="log1p", time_scale=None)

    runs_list: list[dict[str, Any]] = []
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

        for ep in range(1, 16):
            for xb, yb in loader:
                _step_decolle_traces(model, opt, xb, yb, aux_heads, thrs)
            sched.step()
            acc_hist.append(model.evaluate(X_te, y_te, decision_start=20) * 100.0)
            cos_hist.append(_measure_cosines(model, "decolle"))
            diag = svd_feedback_diagnostics(model, mode="dfa", ref_bs=ref_bs)
            drift_hist.append([float(x) for x in diag["drift_rel"]])
            erank_hist.append([float(x) for x in diag["erank"]])

        runs_list.append(
            {
                "seed": seed,
                "mode": "decolle_traces",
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

    runs_by_mode = dict(existing_h["runs"])
    runs_by_mode["decolle_traces"] = runs_list
    ordered_modes = [m for m in ["bptt_15ep_thr", "bptt_30ep_norho", "decolle", "decolle_traces", "weight_mirroring"] if m in runs_by_mode]
    stats_h = _summarize_runs(runs_by_mode, ordered_modes)
    paired_h = dict(existing_h.get("paired", {}))
    if ref_98 is not None and "track_d_real_shd" in ref_98:
        cov_fin = [r["final_acc"] for r in ref_98["track_d_real_shd"]["runs"]["ddr_v4_cov"]]
        paired_h["cov98_vs_decolle_traces"] = _paired_summary(cov_fin, [r["final_acc"] for r in runs_list])
    fin = [r["final_acc"] for r in runs_list]
    dt = float(time.time() - t0)
    print(f"  {'decolle_traces':<17} | fin={np.mean(fin):5.2f}%+/-{np.std(fin, ddof=0):4.2f}% ({dt:.1f}s)")
    del X_tr, y_tr, X_te, y_te
    gc.collect()
    return {
        "elapsed_seconds": float(existing_h.get("elapsed_seconds", 0.0) + dt),
        "decolle_traces_elapsed_seconds": dt,
        "runs": runs_by_mode,
        "stats": stats_h,
        "paired": paired_h,
    }


def render_plot(out_dir: Path, payload: dict[str, Any], ref_98: dict[str, Any] | None, ref_96: dict[str, Any] | None) -> None:
    """Render 4-panel Project 9.10 figure and sync to paper figures directory."""
    if not all(k in payload for k in ("track_f", "track_g", "track_h")):
        print("[SKIP] render_plot waiting until track_f, track_g, track_h are populated.")
        return

    paper_fig_dir = out_dir.parents[2] / "papers" / "paper1_ddr_neurips2026" / "figures"
    rc = {
        "font.size": 10.2,
        "axes.titlesize": 10.8,
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.0,
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))

        # Panel A: SCFD Single-Sample / Tonic & Literal B=1 Streaming (Track F1 & F2)
        ax = axes[0, 0]
        tf = payload["track_f"]
        f1 = tf["f1_scfd_b64"]["stats"]
        f2 = tf["f2_scfd_b1_stream"]["stats"]
        dfa98_m = ref_98["track_c_scfd"]["stats"]["dfa_fair"]["final_mean"] if ref_98 else 86.95
        dfa98_s = ref_98["track_c_scfd"]["stats"]["dfa_fair"]["final_std"] if ref_98 else 1.96
        labels_a = [
            "DFA Fair\n(B=64)",
            "Cov Batch\n(B=64)",
            "Cov Tonic\n(B=64,\n0-batch)",
            "Cov Uncent.\n(B=64,\n0-batch)",
            "DFA Fair\n(B=1 stream)",
            "Cov Tonic\n(B=1 stream)",
        ]
        vals_a = [
            dfa98_m,
            f1["cov_batch"]["final_mean"],
            f1["cov_tonic"]["final_mean"],
            f1["cov_uncentered"]["final_mean"],
            f2["dfa_fair_b1"]["final_mean"],
            f2["cov_tonic_b1"]["final_mean"],
        ]
        errs_a = [
            dfa98_s,
            f1["cov_batch"]["final_std"],
            f1["cov_tonic"]["final_std"],
            f1["cov_uncentered"]["final_std"],
            f2["dfa_fair_b1"]["final_std"],
            f2["cov_tonic_b1"]["final_std"],
        ]
        cols_a = ["#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd", "#7f7f7f", "#d62728"]
        bars = ax.bar(np.arange(len(labels_a)), vals_a, yerr=errs_a, capsize=3.5, color=cols_a, alpha=0.88)
        for b, v, e in zip(bars, vals_a, errs_a):
            ax.text(b.get_x() + b.get_width() / 2.0, v + e + 1.1, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.axvline(3.5, color="#555555", ls="--", lw=1.0, alpha=0.6)
        ax.set_xticks(np.arange(len(labels_a)))
        ax.set_xticklabels(labels_a, fontsize=7.6)
        ax.set_ylim(60, 107)
        ax.set_ylabel("20-Class SCFD Final Test Acc. (%)")
        p_b1 = tf["f2_scfd_b1_stream"]["paired"]["tonic_b1_vs_dfa_b1_final"]["p_value"]
        ax.set_title(f"A. Zero-Batch Tonic & Literal B=1 Streaming (B=1 p={p_b1:.3f})", fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

        # Panel B: Real SHD Zero-Batch Centering vs. Batch & DFA Fair (Track F3)
        ax = axes[0, 1]
        f3 = tf["f3_real_shd_zero_batch"]["stats"]
        shd98 = ref_98["track_d_real_shd"]["stats"] if ref_98 else None
        labels_b = ["DFA Fair\n(9.8 ref)", "Cov Batch\n(9.8 ref)", "Cov Tonic\n(0-batch)", "Cov Uncentered\n(0-batch)"]
        vals_b = [
            shd98["dfa_fair"]["final_mean"] if shd98 else 44.56,
            shd98["ddr_v4_cov"]["final_mean"] if shd98 else 63.57,
            f3["cov_tonic"]["final_mean"],
            f3["cov_uncentered"]["final_mean"],
        ]
        errs_b = [
            shd98["dfa_fair"]["final_std"] if shd98 else 2.48,
            shd98["ddr_v4_cov"]["final_std"] if shd98 else 1.65,
            f3["cov_tonic"]["final_std"],
            f3["cov_uncentered"]["final_std"],
        ]
        cols_b = ["#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd"]
        bars = ax.bar(np.arange(4), vals_b, yerr=errs_b, capsize=4, color=cols_b, alpha=0.88)
        for b, v, e in zip(bars, vals_b, errs_b):
            ax.text(b.get_x() + b.get_width() / 2.0, v + e + 1.2, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(labels_b, fontsize=8.4)
        ax.set_ylim(25, 76)
        ax.set_ylabel("Official Real SHD Final Test Acc. (%)")
        ax.set_title("B. Real SHD Without Mini-Batch Centering (Track F3)", fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

        # Panel C: Real SHD Representation Sensitivity (Track G)
        ax = axes[1, 0]
        tg = payload["track_g"]["regimes"]
        x_g = np.arange(3)
        w_g = 0.25
        dfa_g = [
            shd98["dfa_fair"]["final_mean"] if shd98 else 44.56,
            tg["binary_tmax"]["stats"]["dfa_fair"]["final_mean"],
            tg["binary_fixed_1s"]["stats"]["dfa_fair"]["final_mean"],
        ]
        dfa_e = [
            shd98["dfa_fair"]["final_std"] if shd98 else 2.48,
            tg["binary_tmax"]["stats"]["dfa_fair"]["final_std"],
            tg["binary_fixed_1s"]["stats"]["dfa_fair"]["final_std"],
        ]
        cov_g = [
            shd98["ddr_v4_cov"]["final_mean"] if shd98 else 63.57,
            tg["binary_tmax"]["stats"]["ddr_v4_cov"]["final_mean"],
            tg["binary_fixed_1s"]["stats"]["ddr_v4_cov"]["final_mean"],
        ]
        cov_e = [
            shd98["ddr_v4_cov"]["final_std"] if shd98 else 1.65,
            tg["binary_tmax"]["stats"]["ddr_v4_cov"]["final_std"],
            tg["binary_fixed_1s"]["stats"]["ddr_v4_cov"]["final_std"],
        ]
        wt_g = [
            shd98["sym_eprop"]["final_mean"] if shd98 else 64.59,
            tg["binary_tmax"]["stats"]["sym_eprop"]["final_mean"],
            tg["binary_fixed_1s"]["stats"]["sym_eprop"]["final_mean"],
        ]
        wt_e = [
            shd98["sym_eprop"]["final_std"] if shd98 else 2.51,
            tg["binary_tmax"]["stats"]["sym_eprop"]["final_std"],
            tg["binary_fixed_1s"]["stats"]["sym_eprop"]["final_std"],
        ]
        b1 = ax.bar(x_g - w_g, dfa_g, w_g, yerr=dfa_e, capsize=3, label="DFA Fair", color="#2ca02c", alpha=0.88)
        b2 = ax.bar(x_g, cov_g, w_g, yerr=cov_e, capsize=3, label="DDR v4-Cov", color="#ff7f0e", alpha=0.92)
        b3 = ax.bar(x_g + w_g, wt_g, w_g, yerr=wt_e, capsize=3, label="WT-DFA", color="#9467bd", alpha=0.88)
        for bars, errs in [(b1, dfa_e), (b2, cov_e), (b3, wt_e)]:
            for b, e in zip(bars, errs):
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2.0, h + e + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
        ax.set_xticks(x_g)
        ax.set_xticklabels(["log1p + t/t_max\n(9.8 baseline)", "Binary Spikes\n+ t/t_max", "Binary Spikes\n+ Fixed 1.0s"], fontsize=8.3)
        ax.set_ylim(10, 78)
        ax.set_ylabel("Official Real SHD Final Test Acc. (%)")
        ax.set_title("C. SHD Representation: Pure Binary & Fixed 1.0s Timeline", fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper right", fontsize=8.0)

        # Panel D: Real SHD Local & BPTT Competitors (Track H)
        ax = axes[1, 1]
        th = payload["track_h"]["stats"]
        bptt15_m = ref_96["stats"]["bptt"]["final_mean"] if ref_96 else 69.08
        bptt15_s = ref_96["stats"]["bptt"]["final_std"] if ref_96 else 3.32
        labels_d = [
            "DECOLLE\n(1-step)",
            "DECOLLE\n(traces)",
            "DFA Fair\n(fixed)",
            "DDR v4-Cov\n(1-phase)",
            "Weight Mirr.\n(2-phase)",
            "WT-DFA\n(Sym.)",
            "BPTT 15ep\n(thr=.002)",
            "BPTT 15ep\n(9.6 ref)",
            "BPTT 30ep\n(no rho)",
        ]
        vals_d = [
            th["decolle"]["final_mean"],
            th["decolle_traces"]["final_mean"] if "decolle_traces" in th else th["decolle"]["final_mean"],
            shd98["dfa_fair"]["final_mean"] if shd98 else 44.56,
            shd98["ddr_v4_cov"]["final_mean"] if shd98 else 63.57,
            th["weight_mirroring"]["final_mean"],
            shd98["sym_eprop"]["final_mean"] if shd98 else 64.59,
            th["bptt_15ep_thr"]["final_mean"],
            bptt15_m,
            th["bptt_30ep_norho"]["final_mean"],
        ]
        errs_d = [
            th["decolle"]["final_std"],
            th["decolle_traces"]["final_std"] if "decolle_traces" in th else th["decolle"]["final_std"],
            shd98["dfa_fair"]["final_std"] if shd98 else 2.48,
            shd98["ddr_v4_cov"]["final_std"] if shd98 else 1.65,
            th["weight_mirroring"]["final_std"],
            shd98["sym_eprop"]["final_std"] if shd98 else 2.51,
            th["bptt_15ep_thr"]["final_std"],
            bptt15_s,
            th["bptt_30ep_norho"]["final_std"],
        ]
        cols_d = ["#8c564b", "#bcbd22", "#2ca02c", "#ff7f0e", "#17becf", "#9467bd", "#e377c2", "#d62728", "#7f0000"]
        if "decolle_traces" not in th:
            labels_d.pop(1)
            vals_d.pop(1)
            errs_d.pop(1)
            cols_d.pop(1)
        bars = ax.bar(np.arange(len(labels_d)), vals_d, yerr=errs_d, capsize=2.8, color=cols_d, alpha=0.88)
        for b, v, e in zip(bars, vals_d, errs_d):
            ax.text(b.get_x() + b.get_width() / 2.0, v + e + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
        ax.set_xticks(np.arange(len(labels_d)))
        ax.set_xticklabels(labels_d, fontsize=6.4)
        ax.set_ylim(25, 92)
        ax.set_ylabel("Official Real SHD Final Test Acc. (%)")
        ax.set_title("D. Empirical SHD Competitors (DECOLLE, WM, & BPTT)", fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

        plt.suptitle("Project 9.10: Online B=1 Tonic Streaming, Binary SHD, & Implemented Baselines (N=5)", fontsize=12.4, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        local_png = out_dir / "rebuttal_stress_tests.png"
        paper_png = paper_fig_dir / "rebuttal_stress_tests.png"
        plt.savefig(local_png, dpi=240, bbox_inches="tight")
        if paper_fig_dir.exists():
            plt.savefig(paper_png, dpi=240, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved figure: {local_png} and synced to {paper_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 9.10: Extended Stress Tests & Competitors")
    parser.add_argument("--track", choices=["all", "f", "g", "h", "h-traces"], default="all")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "results_9_10_rebuttal.json"
    p98_path = out_dir.parent / "project_9_8_covariant_ddr" / "results_9_8_covariant.json"
    p96_path = out_dir.parent / "project_9_6_real_shd_benchmark" / "results_9_6_real_shd.json"
    ref_98 = json.loads(p98_path.read_text(encoding="utf-8")) if p98_path.exists() else None
    ref_96 = json.loads(p96_path.read_text(encoding="utf-8")) if p96_path.exists() else None

    payload: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {"seeds": SEEDS, "ddof": 0}

    if args.plot_only:
        render_plot(out_dir, payload, ref_98, ref_96)
        return

    t_all = time.time()
    if args.track in {"all", "f"}:
        payload["track_f"] = run_track_f_centering(SEEDS, ref_98)
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[CHECKPOINT] Saved Track F to {json_path}")

    if args.track in {"all", "g"}:
        payload["track_g"] = run_track_g_shd_repr(SEEDS)
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[CHECKPOINT] Saved Track G to {json_path}")

    if args.track == "h-traces":
        payload["track_h"] = run_decolle_traces_only(SEEDS, payload.get("track_h", {}), ref_98)
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[CHECKPOINT] Updated Track H with decolle_traces in {json_path}")

    if args.track in {"all", "h"}:
        payload["track_h"] = run_track_h_competitors(SEEDS, ref_98)
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[CHECKPOINT] Saved Track H to {json_path}")

    payload["total_elapsed_seconds"] = float(
        sum(
            payload[k]["elapsed_seconds"]
            for k in ("track_f", "track_g", "track_h")
            if k in payload
        )
    )
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved complete Project 9.10 results: {json_path} (session {time.time()-t_all:.1f}s)")
    render_plot(out_dir, payload, ref_98, ref_96)


if __name__ == "__main__":
    main()
