"""
Project 9.1: Deep Routing Reliability (L=4 & L=5 on Temporal XOR)
=====================================================================
Validates anti-lockout stabilization (smooth NMDA proximity gate,
depth-scaled feedback plasticity, recurrent Frobenius norm bounding) in
DDRv4RecurrentSNN against fixed DFA and the unstabilized DDRv3RecurrentSNN
baseline across 5 seeds at L=4 and L=5.
"""

import argparse
import gc
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from ddr_lab import DDRv4RecurrentSNN, generate_temporal_xor


SEEDS = [42, 7, 13, 99, 2024]
EPOCHS = 40
BATCH_SIZE = 64
LR = 0.03
THRESHOLD_LR = 0.005
ALPHA = 0.92
DECISION_START = 14
DEPTH_CONFIGS = {
    4: (20, 16, 12, 10),
    5: (20, 18, 16, 14, 12),
}


def run_single_condition(
    method: str,
    depth: int,
    hidden_dims: tuple[int, ...],
    seed: int,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
) -> dict:
    """Train one method on `X_train` and evaluate generalization on held-out `X_test`."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    if method == "ddr_v4":
        model = DDRv4RecurrentSNN(
            n_in=5,
            hidden_dims=hidden_dims,
            n_out=2,
            alpha=ALPHA,
            threshold_lr=THRESHOLD_LR,
            feedback_radius=0.4,
            max_rec_norm=2.5,
            use_leaky_readout=False,
            seed=seed,
        )
        step_kwargs = dict(
            decision_start=DECISION_START,
            eta_B=0.15,
            beta=0.85,
            beta_ap=0.92,
            adapt_B=True,
            gate_mode="v4",
            depth_scale_lr=True,
        )
    elif method == "dfa_fair":
        model = DDRv4RecurrentSNN(
            n_in=5,
            hidden_dims=hidden_dims,
            n_out=2,
            alpha=ALPHA,
            threshold_lr=THRESHOLD_LR,
            feedback_radius=0.4,
            max_rec_norm=2.5,
            use_leaky_readout=False,
            seed=seed,
        )
        step_kwargs = dict(
            decision_start=DECISION_START,
            eta_B=0.0,
            beta=0.85,
            beta_ap=0.92,
            adapt_B=False,
            gate_mode="v4",
            depth_scale_lr=False,
        )
    elif method == "ddr_v3":
        model = DDRv4RecurrentSNN(
            n_in=5,
            hidden_dims=hidden_dims,
            n_out=2,
            alpha=ALPHA,
            threshold_lr=THRESHOLD_LR,
            feedback_radius=0.1,
            max_rec_norm=0.0,
            use_leaky_readout=False,
            seed=seed,
        )
        step_kwargs = dict(
            decision_start=DECISION_START,
            eta_B=0.02,
            beta=0.85,
            beta_ap=0.95,
            adapt_B=True,
            gate_mode="v3",
            depth_scale_lr=False,
        )
    else:  # dfa (legacy)
        model = DDRv4RecurrentSNN(
            n_in=5,
            hidden_dims=hidden_dims,
            n_out=2,
            alpha=ALPHA,
            threshold_lr=THRESHOLD_LR,
            feedback_radius=0.4,
            max_rec_norm=0.0,
            use_leaky_readout=False,
            seed=seed,
        )
        step_kwargs = dict(
            decision_start=DECISION_START,
            eta_B=0.0,
            beta=0.85,
            beta_ap=0.92,
            adapt_B=False,
            gate_mode="v3",
            depth_scale_lr=False,
        )

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)

    acc_history = []
    align_history = []
    transition_epoch = None

    for epoch in range(1, EPOCHS + 1):
        for xb, yb in loader:
            model.local_train_step(xb, yb, optimizer, **step_kwargs)

        acc_pct = model.evaluate(X_test, y_test, decision_start=DECISION_START) * 100.0
        acc_history.append(acc_pct)
        align_history.append(float(np.mean(model.get_alignment_cosines())))

        if transition_epoch is None and acc_pct >= 95.0:
            transition_epoch = epoch

    peak_acc = float(max(acc_history))
    final_acc = float(acc_history[-1])
    sustained = bool(transition_epoch is not None and final_acc >= 90.0)

    del model, optimizer
    gc.collect()

    return {
        "seed": seed,
        "depth": depth,
        "method": method,
        "transition_epoch": transition_epoch,
        "transitioned": transition_epoch is not None,
        "sustained_transition": sustained,
        "peak_acc": peak_acc,
        "final_acc": final_acc,
        "acc_history": acc_history,
        "align_history": align_history,
    }


def render_plot(out_dir: Path, summary: dict) -> None:
    """Render 3-panel depth reliability publication figure from saved `results_9_1.json`."""
    methods = ["dfa", "dfa_fair", "ddr_v3", "ddr_v4"]
    labels = {
        "dfa": "DFA (v3/Unc.)",
        "dfa_fair": "DFA Fair (v4+rho)",
        "ddr_v3": "DDR v3",
        "ddr_v4": "DDR v4",
    }
    epochs_x = np.arange(1, int(summary["epochs"]) + 1)
    colors = {"dfa": "#7f7f7f", "dfa_fair": "#2ca02c", "ddr_v3": "#ff7f0e", "ddr_v4": "#1f77b4"}
    styles = {"dfa": ":", "dfa_fair": "-.", "ddr_v3": "--", "ddr_v4": "-"}

    rc = {
        "font.size": 10.8,
        "axes.titlesize": 10.6,
        "axes.labelsize": 10.4,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.6,
        "legend.fontsize": 8.4,
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9))
        for panel_idx, depth in enumerate([4, 5]):
            ax = axes[panel_idx]
            d_res = summary["depths"][str(depth)]
            for method in methods:
                hist = np.array([r["acc_history"] for r in d_res[method]["runs"]])
                mean_c = hist.mean(axis=0)
                std_c = hist.std(axis=0)
                sust_n = d_res[method]["sustained_count"]
                ax.plot(
                    epochs_x,
                    mean_c,
                    color=colors[method],
                    linestyle=styles[method],
                    linewidth=2.2,
                    label=f"{labels[method]} ({sust_n}/5 sust.)",
                )
                ax.fill_between(epochs_x, np.clip(mean_c - std_c, 0, 100), np.clip(mean_c + std_c, 0, 100), color=colors[method], alpha=0.12)

            ax.axhline(95.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7, label="95% Phase Threshold")
            ax.set_title(f"Temporal XOR L={depth} (N=5 Seeds)", fontweight="bold")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Held-Out Test Accuracy (%)")
            ax.set_ylim(24, 104)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="lower right", fontsize=8.2, framealpha=0.95)

        ax = axes[2]
        x_pos = np.arange(len(methods))
        width = 0.31
        gap = 0.06
        rel_l4 = [summary["depths"]["4"][m]["sustained_pct"] for m in methods]
        rel_l5 = [summary["depths"]["5"][m]["sustained_pct"] for m in methods]
        bars1 = ax.bar(x_pos - width / 2 - gap / 2, rel_l4, width, label="L=4 (4 hidden)", color="#4c78a8")
        bars2 = ax.bar(x_pos + width / 2 + gap / 2, rel_l5, width, label="L=5 (5 hidden)", color="#e45756")

        for bars, dx in [(bars1, -0.055), (bars2, +0.055)]:
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2.0 + dx, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

        ax.set_xticks(x_pos)
        ax.set_xticklabels([labels[m] for m in methods], rotation=14, ha="right", rotation_mode="anchor", fontsize=9.2)
        ax.set_ylim(0, 132)
        ax.set_ylabel("Sustained Phase-Transition Reliability (%)")
        ax.set_title("Controlled Deep Reliability", fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper center", ncol=2, fontsize=8.2, framealpha=0.95)

        plt.tight_layout(w_pad=1.6)
        plot_path = out_dir / "ddrv4_depth_reliability.png"
        plt.savefig(plot_path, dpi=240, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved figure: {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 9.1: DDR v4 Deep Reliability Benchmark")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figure from saved results_9_1.json without retraining")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "results_9_1.json"
    if args.plot_only:
        with open(json_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        render_plot(out_dir, summary)
        return

    t_start = time.time()

    print("=" * 72)
    print("PROJECT 9.1: DDR v4 DEEP RELIABILITY BENCHMARK (L=4 & L=5 TEMPORAL XOR)")
    print("  Protocol: Held-out Test Split + Controlled DFA-Fair Baseline")
    print("=" * 72)

    X_train, y_train = generate_temporal_xor(batch_size=640, num_steps=20, seed=100)
    X_test, y_test = generate_temporal_xor(batch_size=640, num_steps=20, seed=2026)
    methods = ["dfa", "dfa_fair", "ddr_v3", "ddr_v4"]
    labels = {
        "dfa": "DFA (v3/Unc.)",
        "dfa_fair": "DFA Fair (v4+rho)",
        "ddr_v3": "DDR v3",
        "ddr_v4": "DDR v4",
    }

    summary = {"seeds": SEEDS, "epochs": EPOCHS, "train_samples": 640, "test_samples": 640, "depths": {}}

    for depth, hidden_dims in DEPTH_CONFIGS.items():
        print(f"\n[Depth L={depth}] Hidden Dims = {hidden_dims}")
        print("-" * 72)
        depth_results = {}

        for method in methods:
            runs = []
            for seed in SEEDS:
                res = run_single_condition(method, depth, hidden_dims, seed, X_train, y_train, X_test, y_test)
                runs.append(res)

            trans_epochs = [r["transition_epoch"] for r in runs if r["transition_epoch"] is not None]
            sustained_runs = [r for r in runs if r["sustained_transition"]]
            n_trans = len(trans_epochs)
            n_sustained = len(sustained_runs)
            peaks = [r["peak_acc"] for r in runs]
            finals = [r["final_acc"] for r in runs]
            mean_trans = float(np.mean(trans_epochs)) if trans_epochs else None
            std_trans = float(np.std(trans_epochs)) if trans_epochs else None

            depth_results[method] = {
                "runs": runs,
                "reliability_count": n_trans,
                "reliability_pct": 100.0 * n_trans / len(SEEDS),
                "sustained_count": n_sustained,
                "sustained_pct": 100.0 * n_sustained / len(SEEDS),
                "mean_transition_epoch": mean_trans,
                "std_transition_epoch": std_trans,
                "mean_peak_acc": float(np.mean(peaks)),
                "std_peak_acc": float(np.std(peaks)),
                "mean_final_acc": float(np.mean(finals)),
                "std_final_acc": float(np.std(finals)),
            }

            trans_str = f"{mean_trans:5.1f} +/- {std_trans:4.1f}" if mean_trans is not None else "  N/A (0/5)"
            print(
                f"  {labels[method]:<18} | Trans: {n_trans}/5 (Sust: {n_sustained}/5) "
                f"| Ep: {trans_str} | Final: {np.mean(finals):6.2f}% +/- {np.std(finals):5.2f}%"
            )
            for r in runs:
                ep_tag = f"ep {r['transition_epoch']:2d}" if r["transition_epoch"] is not None else "FAIL "
                print(f"      seed={r['seed']:<4} -> {ep_tag} | sust={r['sustained_transition']} | peak={r['peak_acc']:6.2f}% | final={r['final_acc']:6.2f}%")

        from ddr_lab import paired_significance
        f_v4 = [r["final_acc"] for r in depth_results["ddr_v4"]["runs"]]
        sig = {}
        for ref in ["dfa", "dfa_fair", "ddr_v3"]:
            f_ref = [r["final_acc"] for r in depth_results[ref]["runs"]]
            t_s, p_v = paired_significance(f_v4, f_ref)
            sig[f"vs_{ref}"] = {"t_stat": t_s, "p_value": p_v}
            print(f"  Paired t (DDR v4 vs {ref}, final acc): t={t_s:+.4f}, p={p_v:.4e}")
        depth_results["significance"] = sig
        summary["depths"][str(depth)] = depth_results

    elapsed = time.time() - t_start
    summary["elapsed_seconds"] = elapsed
    print(f"\nCompleted Project 9.1 in {elapsed:.1f}s")

    json_path = out_dir / "results_9_1.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved metrics: {json_path}")

    render_plot(out_dir, summary)


if __name__ == "__main__":
    main()
