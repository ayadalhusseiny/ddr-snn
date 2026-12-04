"""
Project 9.3: 20-Class Spiking Cochlear Digits (SHD) Benchmark (5 Seeds)
=======================================================================
Evaluates BPTT, DFA Fair (v4+rho, Fixed B), and DDR v4 (with Oja decorrelation & elastic
synaptic anchor) across 5 seeds on 20-class Cochlear Formant Digits (70 ch, T=25).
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
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ddr_lab import (
    DDRv4RecurrentSNN,
    generate_cochlear_shd_digits,
    paired_significance,
)


SEEDS = [42, 7, 13, 99, 2024]
EPOCHS = 12
NUM_STEPS = 25
DECISION_START = 18
N_CHANNELS = 70
N_CLASSES = 20
BATCH_SIZE = 64
HIDDEN_DIMS = (128, 64)


def run_seed_mode(mode: str, seed: int, X_train, y_train, X_test, y_test) -> dict:
    """Train and evaluate one algorithm (`bptt`, `dfa_fair`, or `ddr_v4`) for one seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DDRv4RecurrentSNN(
        n_in=N_CHANNELS,
        hidden_dims=HIDDEN_DIMS,
        n_out=N_CLASSES,
        alpha=0.90,
        threshold_lr=0.0,
        feedback_radius=0.12,
        max_rec_norm=2.5,
        use_leaky_readout=True,
        rec_init_scale=0.25,
        seed=seed,
    )
    lr = 0.006 if mode == "bptt" else 0.012
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)

    test_acc_history = []
    cos_l1_history = []
    cos_l2_history = []

    for epoch in range(1, EPOCHS + 1):
        eta_ep = 1.5e-3 * (0.85 ** (epoch - 1))
        for xb, yb in train_loader:
            if mode == "bptt":
                logits = model(xb, differentiable=True)[:, DECISION_START:, :].mean(dim=1)
                loss = loss_fn(logits, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                model.enforce_recurrent_bound()
            elif mode == "dfa_fair":
                model.local_train_step(
                    xb,
                    yb,
                    optimizer,
                    decision_start=DECISION_START,
                    eta_B=0.0,
                    beta=0.85,
                    beta_ap=0.92,
                    adapt_B=False,
                    gate_mode="v4",
                    use_readout_trace=True,
                    gate_steepness=1.1,
                )
            else:  # ddr_v4
                model.local_train_step(
                    xb,
                    yb,
                    optimizer,
                    decision_start=DECISION_START,
                    eta_B=eta_ep,
                    beta=0.85,
                    beta_ap=0.92,
                    adapt_B=True,
                    gate_mode="v4",
                    oja_decorrelate=True,
                    anchor_decay=0.005,
                    depth_scale_lr=True,
                    use_readout_trace=True,
                    gate_steepness=1.1,
                )

        test_acc = model.evaluate(X_test, y_test, decision_start=DECISION_START) * 100.0
        test_acc_history.append(test_acc)
        c1, c2 = model.get_alignment_cosines()
        cos_l1_history.append(c1)
        cos_l2_history.append(c2)

    del model, optimizer
    gc.collect()

    return {
        "seed": seed,
        "mode": mode,
        "early_ep4_acc": float(test_acc_history[3]),
        "final_acc": float(test_acc_history[-1]),
        "peak_acc": float(max(test_acc_history)),
        "test_acc_history": test_acc_history,
        "cos_l1_history": cos_l1_history,
        "cos_l2_history": cos_l2_history,
    }


def render_plot(out_dir: Path, payload: dict) -> None:
    """Render 3-panel SCFD publication figure from saved `results_9_3.json` metrics."""
    modes = ["bptt", "dfa_fair", "ddr_v4"]
    labels = {"bptt": "BPTT", "dfa_fair": "DFA Fair\n(v4+rho)", "ddr_v4": "DDR v4"}
    epochs_n = int(payload["epochs"])
    all_runs = payload["runs"]
    early_scores = {m: payload["stats"][m]["early_scores"] for m in modes}
    final_scores = {m: payload["stats"][m]["final_scores"] for m in modes}
    p_ep12 = float(payload["paired_t_ep12_ddr_v4_vs_dfa_fair"]["p_value"])

    rc = {
        "font.size": 10.8,
        "axes.titlesize": 10.8,
        "axes.labelsize": 10.4,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.6,
        "legend.fontsize": 8.5,
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.85))
        epochs_x = np.arange(1, epochs_n + 1)
        styles = {
            "bptt": ("#d62728", ":", "BPTT"),
            "dfa_fair": ("#2ca02c", "--", "DFA Fair (v4+rho)"),
            "ddr_v4": ("#1f77b4", "-", "DDR v4 [Ours]"),
        }

        ax = axes[0]
        for m in modes:
            col, ls, name = styles[m]
            hist = np.array([r["test_acc_history"] for r in all_runs[m]])
            mean_c, std_c = hist.mean(axis=0), hist.std(axis=0)
            ax.plot(epochs_x, mean_c, color=col, linestyle=ls, lw=2.3, label=f"{name} ({mean_c[-1]:.2f}%)")
            ax.fill_between(epochs_x, mean_c - std_c, mean_c + std_c, color=col, alpha=0.14)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("20-Class Test Accuracy (%)")
        ax.set_title("Synthetic Cochlear Digits (SCFD, N=5)", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.8)

        ax = axes[1]
        x_pos = np.arange(len(modes))
        width = 0.35
        ep4_means = [np.mean(early_scores[m]) for m in modes]
        ep4_stds = [np.std(early_scores[m]) for m in modes]
        ep12_means = [np.mean(final_scores[m]) for m in modes]
        ep12_stds = [np.std(final_scores[m]) for m in modes]

        b1 = ax.bar(x_pos - width / 2, ep4_means, width, yerr=ep4_stds, capsize=4, label="Early (Epoch 4)", color="#72b7b2")
        b2 = ax.bar(x_pos + width / 2, ep12_means, width, yerr=ep12_stds, capsize=4, label="Final (Epoch 12)", color="#4c78a8")
        for bars, errs in [(b1, ep4_stds), (b2, ep12_stds)]:
            for bar, err in zip(bars, errs):
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + err + 1.8,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                )
        ax.set_xticks(x_pos)
        ax.set_xticklabels([labels[m] for m in modes], fontsize=9.6)
        ax.set_ylim(0, 122)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"SCFD Early vs Final (Ep12 p={p_ep12:.3f})", fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper left", fontsize=8.8)

        ax = axes[2]
        for m, col, ls, tag in [
            ("ddr_v4", "#1f77b4", "-", "DDR v4"),
            ("dfa_fair", "#2ca02c", ":", "DFA Fair"),
        ]:
            l1_arr = np.array([r["cos_l1_history"] for r in all_runs[m]]).mean(axis=0)
            l2_arr = np.array([r["cos_l2_history"] for r in all_runs[m]]).mean(axis=0)
            ax.plot(epochs_x, l2_arr, color=col, linestyle=ls, lw=2.3, label=f"{tag} Layer 2 ({l2_arr[-1]:+.3f})")
            ax.plot(epochs_x, l1_arr, color=col, linestyle="-.", lw=1.8, alpha=0.85, label=f"{tag} Layer 1 ({l1_arr[-1]:+.3f})")
        ax.axhline(0.0, color="gray", linestyle=":", alpha=0.6)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Alignment Cosine Similarity")
        ax.set_title("SCFD Feedback Alignment Dynamics", fontweight="bold")
        ax.set_ylim(-0.02, 0.34)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

        plt.tight_layout(w_pad=1.5)
        plot_path = out_dir / "shd_cochlear_benchmark_5seeds.png"
        plt.savefig(plot_path, dpi=240, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved figure: {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 9.3: 20-Class SCFD Benchmark")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figure from saved results_9_3.json without retraining")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "results_9_3.json"
    if args.plot_only:
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        render_plot(out_dir, payload)
        return

    t_start = time.time()

    print("=" * 75)
    print("PROJECT 9.3: 20-CLASS SYNTHETIC COCHLEAR FORMANT DIGITS (SCFD, 5 SEEDS)")
    print("=" * 75)

    X_train, y_train = generate_cochlear_shd_digits(
        n_samples=1600, num_steps=NUM_STEPS, n_channels=N_CHANNELS, n_classes=N_CLASSES, seed=10, split="train"
    )
    X_test, y_test = generate_cochlear_shd_digits(
        n_samples=400, num_steps=NUM_STEPS, n_channels=N_CHANNELS, n_classes=N_CLASSES, seed=20, split="test"
    )
    print(f"[OK] SCFD Dataset (SHD-modeled): {len(X_train)} train / {len(X_test)} test (70 ch, 20 classes, T={NUM_STEPS})")

    modes = ["bptt", "dfa_fair", "ddr_v4"]
    labels = {"bptt": "BPTT", "dfa_fair": "DFA Fair (v4+rho)", "ddr_v4": "DDR v4"}
    all_runs = {m: [] for m in modes}

    print("\n  Seed | BPTT (Ep4 / Ep12) | DFA-Fair(Ep4/12)  | DDR v4 (Ep4 / Ep12) | Final Diff")
    print("  " + "-" * 78)

    for seed in SEEDS:
        ep4_s, ep12_s = {}, {}
        for mode in modes:
            res = run_seed_mode(mode, seed, X_train, y_train, X_test, y_test)
            all_runs[mode].append(res)
            ep4_s[mode] = res["early_ep4_acc"]
            ep12_s[mode] = res["final_acc"]

        diff = ep12_s["ddr_v4"] - ep12_s["dfa_fair"]
        print(
            f"  {seed:<4} |  {ep4_s['bptt']:5.2f}% / {ep12_s['bptt']:5.2f}%  |  {ep4_s['dfa_fair']:5.2f}% / {ep12_s['dfa_fair']:5.2f}%  "
            f"|   {ep4_s['ddr_v4']:5.2f}% / {ep12_s['ddr_v4']:5.2f}%  |  {diff:+6.2f}%"
        )

    early_scores = {m: [r["early_ep4_acc"] for r in all_runs[m]] for m in modes}
    final_scores = {m: [r["final_acc"] for r in all_runs[m]] for m in modes}
    peak_scores = {m: [r["peak_acc"] for r in all_runs[m]] for m in modes}

    t_ep4, p_ep4 = paired_significance(early_scores["ddr_v4"], early_scores["dfa_fair"])
    t_ep12, p_ep12 = paired_significance(final_scores["ddr_v4"], final_scores["dfa_fair"])
    t_pk, p_pk = paired_significance(peak_scores["ddr_v4"], peak_scores["dfa_fair"])
    t_bptt, p_bptt = paired_significance(final_scores["ddr_v4"], final_scores["bptt"])

    elapsed = time.time() - t_start
    print("  " + "-" * 78)
    for m in modes:
        arr4 = np.array(early_scores[m])
        arr12 = np.array(final_scores[m])
        arrpk = np.array(peak_scores[m])
        print(
            f"  {labels[m]:<17} | Ep4: {arr4.mean():5.2f}% +/- {arr4.std():4.2f}% "
            f"| Ep12: {arr12.mean():5.2f}% +/- {arr12.std():4.2f}% | Peak: {arrpk.mean():5.2f}% +/- {arrpk.std():4.2f}%"
        )
    print(f"  DDR v4 vs DFA-Fair Ep4 : {np.mean(early_scores['ddr_v4']) - np.mean(early_scores['dfa_fair']):+.2f}% (t={t_ep4:+.4f}, p={p_ep4:.4e})")
    print(f"  DDR v4 vs DFA-Fair Ep12: {np.mean(final_scores['ddr_v4']) - np.mean(final_scores['dfa_fair']):+.2f}% (t={t_ep12:+.4f}, p={p_ep12:.4e})")
    print(f"  DDR v4 vs DFA-Fair Peak: {np.mean(peak_scores['ddr_v4']) - np.mean(peak_scores['dfa_fair']):+.2f}% (t={t_pk:+.4f}, p={p_pk:.4e})")
    print(f"  DDR v4 vs BPTT Ep12    : {np.mean(final_scores['ddr_v4']) - np.mean(final_scores['bptt']):+.2f}% (t={t_bptt:+.4f}, p={p_bptt:.4e})")
    print(f"  Elapsed: {elapsed:.1f}s")

    payload = {
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "num_steps": NUM_STEPS,
        "decision_start": DECISION_START,
        "n_channels": N_CHANNELS,
        "n_classes": N_CLASSES,
        "dfa_fair_gate_mode": "v4",
        "dfa_fair_gate_steepness": 1.1,
        "stats": {
            m: {
                "early_ep4_mean": float(np.mean(early_scores[m])),
                "early_ep4_std": float(np.std(early_scores[m])),
                "final_mean": float(np.mean(final_scores[m])),
                "final_std": float(np.std(final_scores[m])),
                "peak_mean": float(np.mean(peak_scores[m])),
                "peak_std": float(np.std(peak_scores[m])),
                "early_scores": early_scores[m],
                "final_scores": final_scores[m],
                "peak_scores": peak_scores[m],
            }
            for m in modes
        },
        "paired_t_ep4_ddr_v4_vs_dfa_fair": {"t_stat": t_ep4, "p_value": p_ep4},
        "paired_t_ep12_ddr_v4_vs_dfa_fair": {"t_stat": t_ep12, "p_value": p_ep12},
        "paired_t_peak_ddr_v4_vs_dfa_fair": {"t_stat": t_pk, "p_value": p_pk},
        "paired_t_ep12_ddr_v4_vs_bptt": {"t_stat": t_bptt, "p_value": p_bptt},
        "runs": all_runs,
        "elapsed_seconds": elapsed,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[OK] Saved metrics: {json_path}")

    render_plot(out_dir, payload)


if __name__ == "__main__":
    main()
