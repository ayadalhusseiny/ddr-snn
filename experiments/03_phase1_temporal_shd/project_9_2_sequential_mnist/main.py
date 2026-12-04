"""
Project 9.2: Progressive Temporal Spiking MNIST Benchmark (5 Seeds)
===================================================================
Evaluates BPTT, DFA (v3/Unc.), DFA Fair (v4+rho), Sym. e-prop, and DDR v4 across
5 independent seeds on Progressive Row-Latency Spiking MNIST (196 ch, T=16, t >= 11)
with a fixed deterministic held-out Poisson test encoding and feedback conditioning diagnostics.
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

from ddr_lab import (
    DDRv4RecurrentSNN,
    encode_progressive_temporal_mnist,
    extract_feedback_tensors,
    get_mnist_loaders,
    paired_significance,
    svd_feedback_diagnostics,
)


SEEDS = [42, 7, 13, 99, 2024]
EPOCHS = 8
NUM_STEPS = 16
DECISION_START = 11
TRAIN_SAMPLES = 3200
TEST_SAMPLES = 2000
BATCH_SIZE = 64
HIDDEN_DIMS = (128, 96, 64)


def run_seed_mode(mode: str, seed: int, train_loader, test_batches) -> dict:
    """Train and evaluate one algorithm (`bptt`, `dfa`, `dfa_fair`, `sym_eprop`, or `ddr_v4`) for one seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DDRv4RecurrentSNN(
        n_in=196,
        hidden_dims=HIDDEN_DIMS,
        n_out=10,
        alpha=0.90,
        threshold_lr=0.0,
        feedback_radius=0.12,
        max_rec_norm=(0.0 if mode == "dfa" else 2.5),
        use_leaky_readout=True,
        rec_init_scale=0.25,
        seed=seed,
    )
    lr = 0.005 if mode == "bptt" else 0.010
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    ref_bs = extract_feedback_tensors(model, mode=mode)
    init_diag = svd_feedback_diagnostics(model, mode=mode, ref_bs=ref_bs)
    test_acc_history = []
    cos_l1_history = []
    cos_l2_history = []
    b_drift_frob_history = []
    b_drift_rel_history = []
    b_erank_history = []
    b_cond_history = []

    for epoch in range(1, EPOCHS + 1):
        eta_ep = 8e-4 * (0.75 ** (epoch - 1))
        for imgs, targets in train_loader:
            spikes = encode_progressive_temporal_mnist(imgs, num_steps=NUM_STEPS)
            if mode == "bptt":
                logits = model(spikes, differentiable=True)[:, DECISION_START:, :].mean(dim=1)
                loss = loss_fn(logits, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                model.enforce_recurrent_bound()
            elif mode == "dfa":
                model.local_train_step(
                    spikes,
                    targets,
                    optimizer,
                    decision_start=DECISION_START,
                    eta_B=0.0,
                    beta=0.85,
                    beta_ap=0.92,
                    adapt_B=False,
                    gate_mode="v3",
                    epsi_decay=0.0,
                    use_readout_trace=False,
                    feedback_mode="dfa",
                )
            elif mode == "dfa_fair":
                model.local_train_step(
                    spikes,
                    targets,
                    optimizer,
                    decision_start=DECISION_START,
                    eta_B=0.0,
                    beta=0.85,
                    beta_ap=0.92,
                    adapt_B=False,
                    gate_mode="v4",
                    epsi_decay=0.0,
                    use_readout_trace=False,
                    feedback_mode="dfa",
                )
            elif mode == "sym_eprop":
                model.local_train_step(
                    spikes,
                    targets,
                    optimizer,
                    decision_start=DECISION_START,
                    eta_B=0.0,
                    beta=0.85,
                    beta_ap=0.92,
                    adapt_B=False,
                    gate_mode="v4",
                    epsi_decay=0.0,
                    use_readout_trace=False,
                    feedback_mode="symmetric",
                )
            else:  # ddr_v4
                model.local_train_step(
                    spikes,
                    targets,
                    optimizer,
                    decision_start=DECISION_START,
                    eta_B=eta_ep,
                    beta=0.85,
                    beta_ap=0.92,
                    adapt_B=True,
                    gate_mode="v4",
                    oja_decorrelate=True,
                    anchor_decay=0.005,
                    epsi_decay=0.0,
                    depth_scale_lr=True,
                    use_readout_trace=False,
                    feedback_mode="ddr",
                )

        correct_total = 0.0
        sample_total = 0
        with torch.no_grad():
            for spikes_te, targets_te in test_batches:
                bs = int(targets_te.shape[0])
                correct_total += model.evaluate(spikes_te, targets_te, decision_start=DECISION_START) * bs
                sample_total += bs
        test_acc = float((correct_total / max(1, sample_total)) * 100.0)
        test_acc_history.append(test_acc)

        cos_vals = model.get_alignment_cosines()
        cos_l1_history.append(cos_vals[0])
        # Store terminal hidden-layer alignment (Layer L3) under legacy `cos_l2_history` key for JSON schema stability.
        cos_l2_history.append(cos_vals[-1])
        diag = svd_feedback_diagnostics(model, mode=mode, ref_bs=ref_bs)
        b_drift_frob_history.append(diag["drift_frob"])
        b_drift_rel_history.append(diag["drift_rel"])
        b_erank_history.append(diag["erank"])
        b_cond_history.append(diag["cond"])

    del model, optimizer
    gc.collect()

    return {
        "seed": seed,
        "mode": mode,
        "ep7_acc": float(test_acc_history[-2]),
        "final_acc": float(test_acc_history[-1]),
        "peak_acc": float(max(test_acc_history)),
        "test_acc_history": test_acc_history,
        "cos_l1_history": cos_l1_history,
        "cos_l2_history": cos_l2_history,
        "init_diagnostics": init_diag,
        "b_drift_frob_history": b_drift_frob_history,
        "b_drift_rel_history": b_drift_rel_history,
        "b_erank_history": b_erank_history,
        "b_cond_history": b_cond_history,
    }


def render_plot(out_dir: Path, payload: dict) -> None:
    """Render 3-panel Temporal MNIST publication figure from saved `results_9_2.json`."""
    modes = ["bptt", "dfa", "dfa_fair", "sym_eprop", "ddr_v4"]
    epochs_n = int(payload["epochs"])
    all_runs = payload["runs"]
    final_scores = {m: payload["stats"][m]["scores"] for m in modes}
    p_fair = float(payload["paired_t_ddr_v4_vs_dfa_fair"]["p_value"])

    rc = {
        "font.size": 10.8,
        "axes.titlesize": 10.6,
        "axes.labelsize": 10.4,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.6,
        "legend.fontsize": 8.2,
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.85))
        epochs_x = np.arange(1, epochs_n + 1)
        styles = {
            "bptt": ("#d62728", ":", "BPTT"),
            "dfa": ("#7f7f7f", ":", "DFA (v3/Unc.)"),
            "dfa_fair": ("#2ca02c", "--", "DFA Fair (v4+rho)"),
            "sym_eprop": ("#9467bd", "-.", "Sym. e-prop"),
            "ddr_v4": ("#1f77b4", "-", "DDR v4 [Ours]"),
        }

        ax = axes[0]
        for m in modes:
            col, ls, name = styles[m]
            hist = np.array([r["test_acc_history"] for r in all_runs[m]])
            mean_c, std_c = hist.mean(axis=0), hist.std(axis=0)
            ax.plot(epochs_x, mean_c, color=col, linestyle=ls, lw=2.3, label=f"{name} ({mean_c[-1]:.2f}%)")
            ax.fill_between(epochs_x, mean_c - std_c, mean_c + std_c, color=col, alpha=0.12)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_title("Progressive Temporal MNIST (N=5)", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.4, framealpha=0.95)

        ax = axes[1]
        box_data = [final_scores[m] for m in modes]
        box_labels = ["BPTT", "DFA\n(v3)", "DFA\nFair", "Sym.\ne-prop", "DDR v4\n[Ours]"]
        try:
            bp = ax.boxplot(box_data, patch_artist=True, showfliers=False, tick_labels=box_labels)
        except TypeError:
            bp = ax.boxplot(box_data, patch_artist=True, showfliers=False, labels=box_labels)
        for patch, c in zip(bp["boxes"], ["#ffcccc", "#dddddd", "#ccffcc", "#e5d8f0", "#99ccff"]):
            patch.set_facecolor(c)
        for i, data in enumerate(box_data):
            jitter = np.linspace(-0.08, 0.08, len(data))
            ax.scatter([i + 1 + j for j in jitter], data, color="black", s=34, zorder=3)
        ax.set_ylabel("Final Test Accuracy (%)")
        ax.set_title(f"5-Seed Spread (v4 vs DFA-Fair p={p_fair:.2e})", fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

        ax = axes[2]
        for m, col, ls, tag in [
            ("ddr_v4", "#1f77b4", "-", "DDR v4"),
            ("dfa_fair", "#2ca02c", "--", "DFA Fair"),
            ("dfa", "#7f7f7f", ":", "DFA (v3)"),
        ]:
            l1_arr = np.array([r["cos_l1_history"] for r in all_runs[m]]).mean(axis=0)
            l2_arr = np.array([r["cos_l2_history"] for r in all_runs[m]]).mean(axis=0)
            ax.plot(epochs_x, l2_arr, color=col, linestyle=ls, lw=2.3, label=f"{tag} Layer L ({l2_arr[-1]:+.3f})")
            ax.plot(epochs_x, l1_arr, color=col, linestyle="-.", lw=1.8, alpha=0.85, label=f"{tag} Layer 1 ({l1_arr[-1]:+.3f})")
        ax.axhline(0.0, color="gray", linestyle=":", alpha=0.6)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Alignment Cosine Similarity")
        ax.set_title("Feedback Weight Alignment", fontweight="bold")
        ax.set_ylim(-0.06, 0.88)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=7.9, framealpha=0.95)

        plt.tight_layout(w_pad=1.5)
        plot_path = out_dir / "temporal_spiking_mnist_5seeds.png"
        plt.savefig(plot_path, dpi=240, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved figure: {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 9.2: Progressive Temporal Spiking MNIST Benchmark")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figure from saved results_9_2.json without retraining")
    parser.add_argument("--download", action="store_true", help="Allow torchvision to download MNIST if missing under `<DATA_ROOT>/mnist`")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "results_9_2.json"
    if args.plot_only:
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        render_plot(out_dir, payload)
        return

    t_start = time.time()

    print("=" * 78)
    print("PROJECT 9.2: PROGRESSIVE TEMPORAL SPIKING MNIST BENCHMARK (CONTROLLED, 5 SEEDS)")
    print("=" * 78)

    train_loader, test_loader = get_mnist_loaders(
        train_samples=TRAIN_SAMPLES,
        test_samples=TEST_SAMPLES,
        batch_size=BATCH_SIZE,
        download=args.download,
    )
    test_gen = torch.Generator().manual_seed(2026)
    test_batches = [
        (encode_progressive_temporal_mnist(imgs, num_steps=NUM_STEPS, generator=test_gen), targets)
        for imgs, targets in test_loader
    ]
    print(
        f"[OK] MNIST Loaders: {TRAIN_SAMPLES} train / {TEST_SAMPLES} test (T={NUM_STEPS}, 196 ch) "
        f"[Frozen Test Encoding seed=2026]"
    )

    modes = ["bptt", "dfa", "dfa_fair", "sym_eprop", "ddr_v4"]
    labels = {
        "bptt": "BPTT",
        "dfa": "DFA (v3/Unc.)",
        "dfa_fair": "DFA Fair (v4+rho)",
        "sym_eprop": "Sym. e-prop",
        "ddr_v4": "DDR v4 [Ours]",
    }
    all_runs = {m: [] for m in modes}

    print("\n  Seed |  BPTT  | DFA(v3) | DFA-Fair | Sym-ep | DDR v4 | v4-DFA_Fair")
    print("  " + "-" * 72)

    for seed in SEEDS:
        seed_scores = {}
        for mode in modes:
            res = run_seed_mode(mode, seed, train_loader, test_batches)
            all_runs[mode].append(res)
            seed_scores[mode] = res["final_acc"]

        diff = seed_scores["ddr_v4"] - seed_scores["dfa_fair"]
        print(
            f"  {seed:<4} | {seed_scores['bptt']:5.2f}% | {seed_scores['dfa']:6.2f}% | "
            f"{seed_scores['dfa_fair']:7.2f}% | {seed_scores['sym_eprop']:5.2f}% | "
            f"{seed_scores['ddr_v4']:5.2f}% | {diff:+6.2f}%"
        )

    ep7_scores = {m: [r["ep7_acc"] for r in all_runs[m]] for m in modes}
    final_scores = {m: [r["final_acc"] for r in all_runs[m]] for m in modes}
    peak_scores = {m: [r["peak_acc"] for r in all_runs[m]] for m in modes}
    t_dfa, p_dfa = paired_significance(final_scores["ddr_v4"], final_scores["dfa"])
    t_fair, p_fair = paired_significance(final_scores["ddr_v4"], final_scores["dfa_fair"])
    t_ep7_fair, p_ep7_fair = paired_significance(ep7_scores["ddr_v4"], ep7_scores["dfa_fair"])
    t_pk_fair, p_pk_fair = paired_significance(peak_scores["ddr_v4"], peak_scores["dfa_fair"])
    t_sym, p_sym = paired_significance(final_scores["ddr_v4"], final_scores["sym_eprop"])
    t_bptt, p_bptt = paired_significance(final_scores["ddr_v4"], final_scores["bptt"])

    diag_ep8_summary = {}
    for m in modes:
        dr_rel = np.array([r["b_drift_rel_history"][-1] for r in all_runs[m]])
        dr_frob = np.array([r["b_drift_frob_history"][-1] for r in all_runs[m]])
        er = np.array([r["b_erank_history"][-1] for r in all_runs[m]])
        cd = np.array([r["b_cond_history"][-1] for r in all_runs[m]])
        diag_ep8_summary[m] = {
            "drift_rel_mean": [float(v) for v in dr_rel.mean(axis=0)],
            "drift_rel_std": [float(v) for v in dr_rel.std(axis=0)],
            "drift_frob_mean": [float(v) for v in dr_frob.mean(axis=0)],
            "drift_frob_std": [float(v) for v in dr_frob.std(axis=0)],
            "erank_mean": [float(v) for v in er.mean(axis=0)],
            "erank_std": [float(v) for v in er.std(axis=0)],
            "cond_mean": [float(v) for v in cd.mean(axis=0)],
            "cond_std": [float(v) for v in cd.std(axis=0)],
        }

    elapsed = time.time() - t_start
    print("  " + "-" * 72)
    for m in modes:
        arr = np.array(final_scores[m])
        arr7 = np.array(ep7_scores[m])
        arrpk = np.array(peak_scores[m])
        d = diag_ep8_summary[m]
        print(
            f"  {labels[m]:<18}: Ep8 {arr.mean():5.2f}%+/-{arr.std():4.2f}% | "
            f"Ep7 {arr7.mean():5.2f}% | Peak {arrpk.mean():5.2f}% | "
            f"RelDrift(L1/L3)={d['drift_rel_mean'][0]:.3f}/{d['drift_rel_mean'][-1]:.3f} | "
            f"Erank(L1/L3)={d['erank_mean'][0]:.2f}/{d['erank_mean'][-1]:.2f}"
        )
    print(f"  DDR v4 vs DFA(v3)   : {np.mean(final_scores['ddr_v4']) - np.mean(final_scores['dfa']):+.2f}% (t={t_dfa:+.4f}, p={p_dfa:.4e})")
    print(f"  DDR v4 vs DFA-Fair Ep8 : {np.mean(final_scores['ddr_v4']) - np.mean(final_scores['dfa_fair']):+.2f}% (t={t_fair:+.4f}, p={p_fair:.4e})")
    print(f"  DDR v4 vs DFA-Fair Ep7 : {np.mean(ep7_scores['ddr_v4']) - np.mean(ep7_scores['dfa_fair']):+.2f}% (t={t_ep7_fair:+.4f}, p={p_ep7_fair:.4e})")
    print(f"  DDR v4 vs DFA-Fair Peak: {np.mean(peak_scores['ddr_v4']) - np.mean(peak_scores['dfa_fair']):+.2f}% (t={t_pk_fair:+.4f}, p={p_pk_fair:.4e})")
    print(f"  DDR v4 vs Sym.e-prop: {np.mean(final_scores['ddr_v4']) - np.mean(final_scores['sym_eprop']):+.2f}% (t={t_sym:+.4f}, p={p_sym:.4e})")
    print(f"  DDR v4 vs BPTT      : {np.mean(final_scores['ddr_v4']) - np.mean(final_scores['bptt']):+.2f}% (t={t_bptt:+.4f}, p={p_bptt:.4e})")
    print(f"  Elapsed: {elapsed:.1f}s")

    payload = {
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "num_steps": NUM_STEPS,
        "decision_start": DECISION_START,
        "train_samples": TRAIN_SAMPLES,
        "test_samples": TEST_SAMPLES,
        "test_encoding_mode": "deterministic_frozen",
        "test_encoding_seed": 2026,
        "stats": {
            m: {
                "mean": float(np.mean(final_scores[m])),
                "std": float(np.std(final_scores[m])),
                "scores": final_scores[m],
                "ep7_mean": float(np.mean(ep7_scores[m])),
                "ep7_std": float(np.std(ep7_scores[m])),
                "ep7_scores": ep7_scores[m],
                "peak_mean": float(np.mean(peak_scores[m])),
                "peak_std": float(np.std(peak_scores[m])),
                "peak_scores": peak_scores[m],
            }
            for m in modes
        },
        "diagnostics_ep8": diag_ep8_summary,
        "paired_t_ddr_v4_vs_dfa": {"t_stat": t_dfa, "p_value": p_dfa},
        "paired_t_ddr_v4_vs_dfa_fair": {"t_stat": t_fair, "p_value": p_fair},
        "paired_t_ep7_ddr_v4_vs_dfa_fair": {"t_stat": t_ep7_fair, "p_value": p_ep7_fair},
        "paired_t_peak_ddr_v4_vs_dfa_fair": {"t_stat": t_pk_fair, "p_value": p_pk_fair},
        "paired_t_ddr_v4_vs_sym_eprop": {"t_stat": t_sym, "p_value": p_sym},
        "paired_t_ddr_v4_vs_bptt": {"t_stat": t_bptt, "p_value": p_bptt},
        "runs": all_runs,
        "elapsed_seconds": elapsed,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[OK] Saved metrics: {json_path}")

    render_plot(out_dir, payload)


if __name__ == "__main__":
    main()
