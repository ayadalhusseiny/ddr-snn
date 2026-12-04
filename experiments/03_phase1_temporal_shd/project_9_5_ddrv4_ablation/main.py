"""
Project 9.5: Systematic Component Ablation of DDR v4 (L=4 Temporal XOR & 20-Class SCFD)
======================================================================================
Isolates the causal contribution of each DDR v4 component under controlled settings:
  Track A (L=4 Temporal XOR, held-out 640-sample test set, 5 seeds x 40 epochs):
    1. DDR v4 Full     (psi_v4 + depth_scale_lr + rho_max=2.5 + adapt_B)
    2. w/o psi_v4      (gate_mode="v3", keeps rho_max=2.5 + depth_scale_lr + adapt_B)
    3. w/o depth_scale (depth_scale_lr=False, keeps psi_v4 + rho_max=2.5 + adapt_B)
    4. w/o rho_max     (max_rec_norm=0.0, keeps psi_v4 + depth_scale_lr + adapt_B)
    5. w/o adapt_B     (DFA Fair: adapt_B=False, keeps psi_v4 + rho_max=2.5)
  Track B (20-Class SCFD, 5 seeds x 12 epochs):
    1. DDR v4 Full     (oja_decorrelate=True, anchor_decay=0.005)
    2. w/o Oja/Anchor  (oja_decorrelate=False, anchor_decay=0.0)
    3. w/o Anchor only (oja_decorrelate=True, anchor_decay=0.0)
    4. DFA Fair        (adapt_B=False)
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
    generate_cochlear_shd_digits,
    generate_temporal_xor,
    paired_significance,
)

SEEDS = [42, 7, 13, 99, 2024]


def run_xor_ablation_condition(cond: str, seed: int, X_tr, y_tr, X_te, y_te) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    max_rec = 0.0 if cond == "no_rho" else 2.5
    gate = "v3" if cond == "no_psi_v4" else "v4"
    depth_scale = cond != "no_depth_scale"
    adapt_b = cond != "dfa_fair"

    model = DDRv4RecurrentSNN(
        n_in=5,
        hidden_dims=(20, 16, 12, 10),
        n_out=2,
        alpha=0.92,
        threshold_lr=0.005,
        feedback_radius=0.4,
        max_rec_norm=max_rec,
        use_leaky_readout=False,
        seed=seed,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)

    hist = []
    trans_ep = None
    for epoch in range(1, 41):
        for xb, yb in loader:
            model.local_train_step(
                xb,
                yb,
                optimizer,
                decision_start=14,
                eta_B=(0.15 if adapt_b else 0.0),
                beta=0.85,
                beta_ap=0.92,
                adapt_B=adapt_b,
                gate_mode=gate,
                depth_scale_lr=depth_scale,
            )
        acc = model.evaluate(X_te, y_te, decision_start=14) * 100.0
        hist.append(acc)
        if trans_ep is None and acc >= 95.0:
            trans_ep = epoch

    final_acc = float(hist[-1])
    sustained = bool(trans_ep is not None and final_acc >= 90.0)
    del model, optimizer
    gc.collect()
    return {
        "seed": seed,
        "condition": cond,
        "transition_epoch": trans_ep,
        "sustained_transition": sustained,
        "peak_acc": float(max(hist)),
        "final_acc": final_acc,
        "acc_history": hist,
    }


def run_scfd_ablation_condition(cond: str, seed: int, X_tr, y_tr, X_te, y_te) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    adapt_b = cond != "dfa_fair"
    oja = cond in {"full", "no_anchor"}
    anchor = 0.005 if cond == "full" else 0.0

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
    optimizer = torch.optim.Adam(model.parameters(), lr=0.012)
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
    hist = []
    for epoch in range(1, 13):
        eta_ep = 1.5e-3 * (0.85 ** (epoch - 1)) if adapt_b else 0.0
        for xb, yb in loader:
            model.local_train_step(
                xb,
                yb,
                optimizer,
                decision_start=18,
                eta_B=eta_ep,
                beta=0.85,
                beta_ap=0.92,
                adapt_B=adapt_b,
                gate_mode="v4",
                oja_decorrelate=oja,
                anchor_decay=anchor,
                depth_scale_lr=True,
                use_readout_trace=True,
                gate_steepness=1.1,
            )
        hist.append(model.evaluate(X_te, y_te, decision_start=18) * 100.0)

    del model, optimizer
    gc.collect()
    return {
        "seed": seed,
        "condition": cond,
        "ep4_acc": float(hist[3]),
        "peak_acc": float(max(hist)),
        "final_acc": float(hist[-1]),
        "acc_history": hist,
    }


XOR_CONDS = ["full", "no_psi_v4", "no_depth_scale", "no_rho", "dfa_fair"]
XOR_LABELS = {
    "full": "DDR v4 Full",
    "no_psi_v4": "w/o psi_v4 (use v3)",
    "no_depth_scale": "w/o Depth Scale",
    "no_rho": "w/o rho_max=2.5",
    "dfa_fair": "w/o adapt_B (DFA Fair)",
}
SCFD_CONDS = ["full", "no_oja_anchor", "no_anchor", "dfa_fair"]
SCFD_LABELS = {
    "full": "DDR v4 Full (Oja+Anchor)",
    "no_oja_anchor": "w/o Oja & Anchor",
    "no_anchor": "w/o Anchor only",
    "dfa_fair": "w/o adapt_B (DFA Fair)",
}


def render_ablation_plot(out_dir: Path, track_a: dict, track_b: dict) -> None:
    """Render 2-panel DDR v4 ablation figure with Table-4-matched .2f precision."""
    rc = {
        "font.size": 11.0,
        "axes.titlesize": 11.8,
        "axes.labelsize": 10.8,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 9.2,
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
        ax = axes[0]
        xp = np.arange(len(XOR_CONDS))
        finals_a = [track_a[c]["mean_final_acc"] for c in XOR_CONDS]
        stds_a = [track_a[c]["std_final_acc"] for c in XOR_CONDS]
        bars = ax.bar(xp, finals_a, yerr=stds_a, capsize=4, color=["#1f77b4", "#ff7f0e", "#9467bd", "#d62728", "#2ca02c"])
        for bar, s_val, c in zip(bars, stds_a, XOR_CONDS):
            sust = track_a[c]["sustained_count"]
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + s_val + 2.0, f"{bar.get_height():.2f}%\n({sust}/5)", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.set_xticks(xp)
        ax.set_xticklabels([XOR_LABELS[c] for c in XOR_CONDS], rotation=16, ha="right", rotation_mode="anchor", fontsize=9.0)
        ax.set_ylim(0, 124)
        ax.set_ylabel("Held-Out Final Accuracy (%)")
        ax.set_title("DDR v4 Ablation at L=4 Temporal XOR (N=5)", fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

        ax = axes[1]
        xp2 = np.arange(len(SCFD_CONDS))
        w = 0.35
        ep4_b = [track_b[c]["mean_ep4_acc"] for c in SCFD_CONDS]
        ep4_errs = [track_b[c]["std_ep4_acc"] for c in SCFD_CONDS]
        fin_b = [track_b[c]["mean_final_acc"] for c in SCFD_CONDS]
        fin_errs = [track_b[c]["std_final_acc"] for c in SCFD_CONDS]
        b1 = ax.bar(xp2 - w / 2, ep4_b, w, yerr=ep4_errs, capsize=4, label="Early (Ep 4)", color="#72b7b2")
        b2 = ax.bar(xp2 + w / 2, fin_b, w, yerr=fin_errs, capsize=4, label="Final (Ep 12)", color="#4c78a8")
        for bars, errs in [(b1, ep4_errs), (b2, fin_errs)]:
            for bar, err in zip(bars, errs):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + err + 2.2, f"{bar.get_height():.2f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
        ax.set_xticks(xp2)
        ax.set_xticklabels([SCFD_LABELS[c] for c in SCFD_CONDS], rotation=14, ha="right", rotation_mode="anchor", fontsize=9.0)
        ax.set_ylim(0, 120)
        ax.set_ylabel("20-Class Test Accuracy (%)")
        ax.set_title("DDR v4 Ablation on 20-Class SCFD (N=5)", fontweight="bold")
        ax.legend(loc="upper right", fontsize=9.2)
        ax.grid(True, axis="y", alpha=0.3)

        plt.tight_layout()
        fig_path = out_dir / "ddrv4_ablation.png"
        plt.savefig(fig_path, dpi=240, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved ablation figure: {fig_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 9.5 DDR v4 Component Ablation")
    parser.add_argument("--plot-only", action="store_true", help="Re-render plot from saved results_9_5_ablation.json")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "results_9_5_ablation.json"
    if args.plot_only:
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        render_ablation_plot(out_dir, payload["track_a_xor_l4"], payload["track_b_scfd"])
        return

    t0 = time.time()
    print("=" * 74)
    print("PROJECT 9.5: DDR v4 COMPONENT ABLATION (TRACK A: L=4 XOR, TRACK B: SCFD)")
    print("=" * 74)

    X_xor_tr, y_xor_tr = generate_temporal_xor(batch_size=640, num_steps=20, seed=100)
    X_xor_te, y_xor_te = generate_temporal_xor(batch_size=640, num_steps=20, seed=2026)

    xor_conds = XOR_CONDS
    xor_labels = XOR_LABELS
    track_a = {}
    print("\n[Track A: L=4 Held-Out Temporal XOR Ablation (40 epochs, 5 seeds)]")
    for c in xor_conds:
        runs = [run_xor_ablation_condition(c, s, X_xor_tr, y_xor_tr, X_xor_te, y_xor_te) for s in SEEDS]
        finals = [r["final_acc"] for r in runs]
        peaks = [r["peak_acc"] for r in runs]
        sust = sum(1 for r in runs if r["sustained_transition"])
        track_a[c] = {
            "runs": runs,
            "sustained_count": sust,
            "sustained_pct": 100.0 * sust / len(SEEDS),
            "mean_final_acc": float(np.mean(finals)),
            "std_final_acc": float(np.std(finals)),
            "mean_peak_acc": float(np.mean(peaks)),
            "std_peak_acc": float(np.std(peaks)),
        }
        print(
            f"  {xor_labels[c]:<24} | Sust: {sust}/5 ({100*sust/5:5.1f}%) "
            f"| Peak: {np.mean(peaks):6.2f}% | Final: {np.mean(finals):6.2f}% +/- {np.std(finals):5.2f}%"
        )

    scfd_tr_X, scfd_tr_y = generate_cochlear_shd_digits(n_samples=1600, num_steps=25, n_channels=70, n_classes=20, seed=10, split="train", use_real_if_available=False)
    scfd_te_X, scfd_te_y = generate_cochlear_shd_digits(n_samples=400, num_steps=25, n_channels=70, n_classes=20, seed=20, split="test", use_real_if_available=False)
    scfd_conds = SCFD_CONDS
    scfd_labels = SCFD_LABELS
    track_b = {}
    print("\n[Track B: 20-Class SCFD Oja/Anchor Ablation (12 epochs, 5 seeds)]")
    for c in scfd_conds:
        runs = [run_scfd_ablation_condition(c, s, scfd_tr_X, scfd_tr_y, scfd_te_X, scfd_te_y) for s in SEEDS]
        ep4s = [r["ep4_acc"] for r in runs]
        finals = [r["final_acc"] for r in runs]
        peaks = [r["peak_acc"] for r in runs]
        track_b[c] = {
            "runs": runs,
            "mean_ep4_acc": float(np.mean(ep4s)),
            "std_ep4_acc": float(np.std(ep4s)),
            "mean_final_acc": float(np.mean(finals)),
            "std_final_acc": float(np.std(finals)),
            "mean_peak_acc": float(np.mean(peaks)),
            "std_peak_acc": float(np.std(peaks)),
        }
        print(
            f"  {scfd_labels[c]:<24} | Ep4: {np.mean(ep4s):5.2f}% +/- {np.std(ep4s):4.2f}% "
            f"| Final: {np.mean(finals):5.2f}% +/- {np.std(finals):4.2f}% | Peak: {np.mean(peaks):5.2f}%"
        )

    payload = {
        "seeds": SEEDS,
        "track_a_xor_l4": track_a,
        "track_b_scfd": track_b,
        "elapsed_seconds": time.time() - t0,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[OK] Saved ablation metrics: {json_path} in {payload['elapsed_seconds']:.1f}s")

    render_ablation_plot(out_dir, track_a, track_b)


if __name__ == "__main__":
    main()
