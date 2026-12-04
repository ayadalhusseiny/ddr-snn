"""
Project 9.6: Real Spiking Heidelberg Digits (SHD) 20-Class Audio Benchmark
=========================================================================
Evaluates BPTT, DFA Fair (matched RowNorm + NMDA gate + spectral bound),
Symmetric e-prop (weight transport B = W_eff^T), and DDR v4 (local NMDA
dendritic adaptation, zero weight transport) across 5 seeds on the official
ZenkeLab SHD HDF5 splits (8,156 training / 2,264 test spoken digits).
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from ddr_lab import (
    DDRv4RecurrentSNN,
    load_shd_split,
    paired_significance,
)

SEEDS = [42, 7, 13, 99, 2024]
NUM_STEPS = 30
N_CHANNELS = 140
DECISION_START = 20
HIDDEN_DIMS = (128, 64)
BATCH_SIZE = 160
EPOCHS = 15


def measure_layer_cosines(model: DDRv4RecurrentSNN, mode: str) -> list[float]:
    """Compute alignment cosine between active feedback matrix B_l and W_eff,l^T."""
    if mode == "sym_eprop":
        return [1.0 for _ in range(model.depth)]
    if mode == "bptt":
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


def run_shd_seed(
    mode: str,
    seed: int,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
) -> dict:
    """Train and evaluate one method/seed pair on real SHD."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DDRv4RecurrentSNN(
        n_in=N_CHANNELS,
        hidden_dims=HIDDEN_DIMS,
        n_out=20,
        alpha=0.90,
        threshold_lr=0.002,
        feedback_radius=0.35,
        max_rec_norm=2.5,
        use_leaky_readout=True,
        rec_init_scale=0.35,
        seed=seed,
    )
    lr = 0.006 if mode == "bptt" else 0.009
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-3
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(X_tr, y_tr),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=gen,
    )

    fb_map = {
        "dfa_fair": "dfa",
        "sym_eprop": "symmetric",
        "ddr_v4": "ddr",
    }

    hist: list[float] = []
    for epoch in range(1, EPOCHS + 1):
        eta_ep = 0.15 * (0.90 ** (epoch - 1)) if mode == "ddr_v4" else 0.0
        for xb, yb in train_loader:
            if mode == "bptt":
                optimizer.zero_grad()
                logits = model(xb, differentiable=True)[:, DECISION_START:, :].mean(dim=1)
                loss = F.cross_entropy(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                model.enforce_recurrent_bound()
            else:
                model.local_train_step(
                    xb,
                    yb,
                    optimizer,
                    decision_start=DECISION_START,
                    eta_B=eta_ep,
                    beta=0.85,
                    beta_ap=0.92,
                    adapt_B=(mode == "ddr_v4"),
                    gate_mode="v4",
                    oja_decorrelate=False,
                    anchor_decay=0.0003 if mode == "ddr_v4" else 0.0,
                    use_readout_trace=True,
                    depth_scale_lr=True,
                    gate_steepness=1.2,
                    feedback_mode=fb_map[mode],
                )
        scheduler.step()
        acc = model.evaluate(X_te, y_te, decision_start=DECISION_START) * 100.0
        hist.append(float(acc))

    cosines = measure_layer_cosines(model, mode)
    res = {
        "seed": seed,
        "mode": mode,
        "ep4_acc": float(hist[3]),
        "ep8_acc": float(hist[7]),
        "ep12_acc": float(hist[11]),
        "peak_acc": float(max(hist)),
        "final_acc": float(hist[-1]),
        "cos_l1": float(cosines[0]),
        "cos_l2": float(cosines[1]),
        "acc_history": hist,
    }
    del model, optimizer, scheduler, train_loader
    gc.collect()
    return res


MODES_9_6 = ["bptt", "sym_eprop", "dfa_fair", "ddr_v4"]
LABELS_9_6 = {
    "bptt": "BPTT (Global)",
    "sym_eprop": "WT-DFA (Sym.)",
    "dfa_fair": "DFA Fair",
    "ddr_v4": "DDR v4 [Ours]",
}
COLORS_9_6 = {
    "bptt": "#d62728",
    "sym_eprop": "#9467bd",
    "dfa_fair": "#2ca02c",
    "ddr_v4": "#1f77b4",
}


def render_real_shd_plot(out_dir: Path, raw: dict, sig_vs_dfa_fair: dict) -> None:
    """Render 2-panel Real SHD figure with Table-7-matched labels."""
    rc = {
        "font.size": 11.0,
        "axes.titlesize": 11.8,
        "axes.labelsize": 10.8,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 9.2,
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))
        epochs_axis = np.arange(1, EPOCHS + 1)

        ax = axes[0]
        for m in MODES_9_6:
            curves = np.array([r["acc_history"] for r in raw[m]], dtype=np.float64)
            mean_c = curves.mean(axis=0)
            std_c = curves.std(axis=0)
            ax.plot(epochs_axis, mean_c, lw=2.3, color=COLORS_9_6[m], label=LABELS_9_6[m])
            ax.fill_between(epochs_axis, mean_c - std_c, mean_c + std_c, color=COLORS_9_6[m], alpha=0.14)
        ax.axhline(5.0, color="#666666", linestyle=":", lw=1.2, label="Chance (5%)")
        ax.set_xlabel("Training Epoch")
        ax.set_ylabel("Official SHD Test Accuracy (%)")
        ax.set_title("Real SHD Learning Curves (N=5, 20 Classes)", fontweight="bold")
        ax.set_xticks([1, 3, 6, 9, 12, 15])
        ax.set_ylim(0, 80)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=9.0)

        ax = axes[1]
        data_box = [[r["final_acc"] for r in raw[m]] for m in MODES_9_6]
        bp = ax.boxplot(
            data_box,
            tick_labels=[LABELS_9_6[m] for m in MODES_9_6],
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#111111", lw=1.8),
        )
        for patch, m in zip(bp["boxes"], MODES_9_6):
            patch.set_facecolor(COLORS_9_6[m])
            patch.set_alpha(0.55)
        for idx_m, m in enumerate(MODES_9_6, start=1):
            vals = [r["final_acc"] for r in raw[m]]
            jitter = np.linspace(-0.08, 0.08, len(vals))
            ax.scatter(
                np.full(len(vals), idx_m) + jitter,
                vals,
                color=COLORS_9_6[m],
                edgecolor="#111111",
                s=36,
                zorder=5,
            )
        ax.set_ylabel("Final Test Accuracy (%)")
        ax.set_title(
            f"Real SHD Final (DDR v4 vs DFA Fair: p={sig_vs_dfa_fair['p_value']:.3f})",
            fontweight="bold",
        )
        ax.set_ylim(15, 80)
        ax.grid(True, axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=9.2)

        plt.tight_layout()
        fig_path = out_dir / "real_shd_5seeds.png"
        plt.savefig(fig_path, dpi=240, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved figure: {fig_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 9.6 Real SHD 20-Class Benchmark")
    parser.add_argument("--plot-only", action="store_true", help="Re-render figure from saved results_9_6_real_shd.json")
    args = parser.parse_args()

    torch.set_num_threads(4)
    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "results_9_6_real_shd.json"
    if args.plot_only:
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        render_real_shd_plot(out_dir, payload["raw"], payload["paired_t_ddr_v4_vs_dfa_fair"])
        return

    t0 = time.time()

    print("=" * 78)
    print("PROJECT 9.6: REAL SHD 20-CLASS SPOKEN DIGITS BENCHMARK (8,156 / 2,264, 5 SEEDS)")
    print("=" * 78)

    t_load = time.time()
    X_tr, y_tr = load_shd_split(
        split="train",
        num_steps=NUM_STEPS,
        n_channels=N_CHANNELS,
        count_mode="log1p",
    )
    X_te, y_te = load_shd_split(
        split="test",
        num_steps=NUM_STEPS,
        n_channels=N_CHANNELS,
        count_mode="log1p",
    )
    print(
        f"Loaded official SHD HDF5 splits in {time.time() - t_load:.2f}s | "
        f"Train={tuple(X_tr.shape)} Test={tuple(X_te.shape)}"
    )

    modes = MODES_9_6
    labels = LABELS_9_6

    raw: dict[str, list[dict]] = {}
    stats: dict[str, dict] = {}

    for m in modes:
        t_m = time.time()
        runs = [run_shd_seed(m, s, X_tr, y_tr, X_te, y_te) for s in SEEDS]
        raw[m] = runs
        finals = [r["final_acc"] for r in runs]
        peaks = [r["peak_acc"] for r in runs]
        ep4s = [r["ep4_acc"] for r in runs]
        ep12s = [r["ep12_acc"] for r in runs]
        cos1 = [r["cos_l1"] for r in runs]
        cos2 = [r["cos_l2"] for r in runs]
        stats[m] = {
            "final_mean": float(np.mean(finals)),
            "final_std": float(np.std(finals)),
            "peak_mean": float(np.mean(peaks)),
            "peak_std": float(np.std(peaks)),
            "ep4_mean": float(np.mean(ep4s)),
            "ep4_std": float(np.std(ep4s)),
            "ep12_mean": float(np.mean(ep12s)),
            "ep12_std": float(np.std(ep12s)),
            "cos_l1_mean": float(np.mean(cos1)),
            "cos_l2_mean": float(np.mean(cos2)),
        }
        print(
            f"  {labels[m]:<15} ({time.time() - t_m:5.1f}s) | "
            f"Ep4: {np.mean(ep4s):5.2f}% | Ep12: {np.mean(ep12s):5.2f}% | "
            f"Peak: {np.mean(peaks):5.2f}% +/- {np.std(peaks):4.2f}% | "
            f"Final: {np.mean(finals):5.2f}% +/- {np.std(finals):4.2f}% | "
            f"cos=[{np.mean(cos1):+.3f}, {np.mean(cos2):+.3f}]"
        )

    def _sig_dict(scores_a: list[float], scores_b: list[float]) -> dict[str, float]:
        t_stat, p_val = paired_significance(scores_a, scores_b)
        diff_mean = float(np.mean(np.array(scores_a, dtype=np.float64) - np.array(scores_b, dtype=np.float64)))
        return {"diff_mean": diff_mean, "t_stat": float(t_stat), "p_value": float(p_val)}

    ddr_finals = [r["final_acc"] for r in raw["ddr_v4"]]
    sig_vs_dfa_fair = _sig_dict(ddr_finals, [r["final_acc"] for r in raw["dfa_fair"]])
    sig_vs_sym = _sig_dict(ddr_finals, [r["final_acc"] for r in raw["sym_eprop"]])
    sig_vs_bptt = _sig_dict(ddr_finals, [r["final_acc"] for r in raw["bptt"]])
    sig_ep12_dfa = _sig_dict(
        [r["ep12_acc"] for r in raw["ddr_v4"]],
        [r["ep12_acc"] for r in raw["dfa_fair"]],
    )

    print(
        f"\nPaired t-tests (DDR v4 Final): "
        f"vs DFA Fair d={sig_vs_dfa_fair['diff_mean']:+.2f}% (t={sig_vs_dfa_fair['t_stat']:+.4f}, p={sig_vs_dfa_fair['p_value']:.4e}) | "
        f"vs Sym. e-prop d={sig_vs_sym['diff_mean']:+.2f}% (p={sig_vs_sym['p_value']:.4e}) | "
        f"vs BPTT d={sig_vs_bptt['diff_mean']:+.2f}% (p={sig_vs_bptt['p_value']:.4e}) | "
        f"Ep12 vs DFA Fair d={sig_ep12_dfa['diff_mean']:+.2f}% (p={sig_ep12_dfa['p_value']:.4e})"
    )

    payload = {
        "seeds": SEEDS,
        "config": {
            "num_steps": NUM_STEPS,
            "n_channels": N_CHANNELS,
            "decision_start": DECISION_START,
            "hidden_dims": list(HIDDEN_DIMS),
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "count_mode": "log1p",
            "alpha": 0.90,
            "feedback_radius": 0.35,
            "max_rec_norm": 2.5,
            "threshold_lr": 0.002,
            "ddr_eta_B": 0.15,
            "ddr_anchor_decay": 0.0003,
            "oja_decorrelate": False,
            "lr_local": 0.009,
            "lr_bptt": 0.006,
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
        },
        "raw": raw,
        "stats": stats,
        "paired_t_ddr_v4_vs_dfa_fair": sig_vs_dfa_fair,
        "paired_t_ddr_v4_vs_sym_eprop": sig_vs_sym,
        "paired_t_ddr_v4_vs_bptt": sig_vs_bptt,
        "paired_t_ep12_ddr_v4_vs_dfa_fair": sig_ep12_dfa,
        "elapsed_seconds": time.time() - t0,
    }
    json_path = out_dir / "results_9_6_real_shd.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[OK] Saved results: {json_path} in {payload['elapsed_seconds']:.1f}s")

    render_real_shd_plot(out_dir, raw, sig_vs_dfa_fair)


if __name__ == "__main__":
    main()
