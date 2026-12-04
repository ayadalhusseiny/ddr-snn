"""Generate publication-grade vector figures for Paper 1 Clean Edition."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
})

CLEAN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CLEAN_DIR.parents[1]
EXP_DIR = PROJECT_ROOT / "experiments" / "03_phase1_temporal_shd"
FIG_DIR = CLEAN_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _box(ax, x, y, w, h, fc, ec, title, body, title_color="#111827", title_fs=8.2, body_fs=6.8):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.025",
        facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2.0, y + h - 0.020, title,
        ha="center", va="top", fontsize=title_fs, fontweight="bold",
        color=title_color, zorder=3,
    )
    ax.text(
        x + w / 2.0, y + (h - 0.070) / 2.0, body,
        ha="center", va="center", fontsize=body_fs,
        color="#1f2937", linespacing=1.32, zorder=3,
    )


def _arrow(ax, x0, y0, x1, y1, color="#374151", label=None, lx=None, ly=None, lw=1.45, ls="-", rad=0.0):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.22,head_length=0.35",
            color=color, lw=lw, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=4,
    )
    if label:
        tx = (x0 + x1) / 2.0 if lx is None else lx
        ty = (y0 + y1) / 2.0 if ly is None else ly
        ax.text(
            tx, ty, label, ha="center", va="center", fontsize=7.0,
            color=color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
            zorder=5,
        )


def build_schematic() -> Path:
    fig, ax = plt.subplots(figsize=(8.8, 3.45))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # 1. Somatic Forward/Recurrent Compartment (Left)
    _box(
        ax, 0.012, 0.06, 0.262, 0.84,
        fc="#eff6ff", ec="#2563eb", title_color="#1d4ed8",
        title=r"Somatic LIF Layer ($l$)",
        body=(
            r"$v^{(l)}(t),\ z^{(l)}(t)$" + "\n"
            r"Recurrent cap: $\|W_{\mathrm{rec}}^{(l)}\|_F \leq \rho_{\max}$" + "\n"
            r"1D traces: $e_{\mathrm{ff}}^{(l)}(t),\ e_{\mathrm{rec}}^{(l)}(t)$" + "\n"
            r"NMDA gate: $\psi(v,\vartheta) > 0$" + "\n"
            r"$\Delta W \propto -\frac{\eta_W}{N_B} \sum_{b,t} \psi \cdot \delta^{(l)} \cdot e$" + "\n"
            r"Threshold homeostasis $\vartheta^{(l)}$"
        ),
        body_fs=6.4,
    )

    # 2. Apical Error Pathway (Top Middle): planar wiring, zero crossings
    _box(
        ax, 0.335, 0.705, 0.335, 0.235,
        fc="#fffbeb", ec="#d97706", title_color="#b45309",
        title="Apical Error Path (Sign-Preserving)",
        body=(
            r"$u^{ap}(t) = \beta_{ap}u^{ap}(t{-}1) + B^{(l)}e^{out}(t)$" + "\n"
            r"$\delta^{(l)}(t)=B^{(l)}e^{out}(t),\ \ \Delta B_{\mathrm{err}} \propto \psi\tanh(u^{ap}) \tilde{e}^{out}$"
        ),
    )

    # 3. Downstream Readout (Center Middle)
    _box(
        ax, 0.335, 0.435, 0.335, 0.188,
        fc="#f8fafc", ec="#475569", title_color="#334155",
        title="Readout & Exogenous Error",
        body=(
            r"$y_{\mathrm{raw}}(t)=W_{\mathrm{out}}z^{(L-1)}(t)$" + "\n"
            r"$e^{out}(t) = (p(t)-\mathbf{t})\,/\,|\mathcal{T}_{\mathrm{dec}}|$"
        ),
    )

    # 4. Single-Phase Covariant Drive (Bottom Middle): explicit Y spacing avoids fraction collisions
    _box(
        ax, 0.335, 0.015, 0.335, 0.325,
        fc="#ecfdf5", ec="#059669", title_color="#047857",
        title="Spike-Readout Covariance (1-Phase)",
        body="",
    )
    cov_cx = 0.335 + 0.335 / 2.0
    ax.text(cov_cx, 0.246, r"$\tilde{z}^{(l)}(t) = (z^{(l)}(t){-}z_{\mathrm{fast}})\odot\psi\ \ |\ \ \Delta\tilde{y}(t)$",
            ha="center", va="center", fontsize=6.1, color="#1f2937", zorder=3)
    ax.text(cov_cx, 0.155, r"$\mathcal{C}^{(l)} = \frac{1}{N_B T}\sum_{b,t}\tilde{z}_b^{(l)}(t)\,\Delta\tilde{y}_b(t)^T$",
            ha="center", va="center", fontsize=6.1, color="#1f2937", zorder=3)
    ax.text(cov_cx, 0.062, r"$\Delta B_{\mathrm{cov}} = \alpha_{\mathrm{cov}}\frac{c}{\overline{\nu}_{\mathrm{row}}(\mathcal{C}^{(l)})}\,\mathcal{C}^{(l)}$  [Sign-Correcting]",
            ha="center", va="center", fontsize=6.1, color="#1f2937", zorder=3)

    # 5. Layer-Local Consolidation (Right)
    _box(
        ax, 0.732, 0.08, 0.258, 0.69,
        fc="#eef2ff", ec="#4f46e5", title_color="#4338ca",
        title="Layer-Local Consolidation",
        body=(
            r"Drive $\Delta B_{\mathrm{raw}}$: $\Delta B_{\mathrm{err}}$ (step), $\Delta B_{\mathrm{cov}}$ (batch)" + "\n"
            r"Oja: $\Delta B_{\mathrm{raw}} - \varsigma_l B(\Delta B_{\mathrm{raw}}^T B)$" + "\n"
            r"Momentum $v_B$ + anchor $\lambda_a B_0$" + "\n"
            r"$B \leftarrow \mathrm{RowNorm}_c((1{-}\lambda_a)(B{+}\eta_B v_B){+}\lambda_a B_0)$" + "\n\n"
            r"Zero $W^T$ | No noise phase"
        ),
        body_fs=5.75,
    )

    # Planar non-crossing arrows
    _arrow(ax, 0.327, 0.815, 0.278, 0.815, color="#b45309", label=r"$\delta^{(l)}$", lx=0.302, ly=0.860)
    _arrow(ax, 0.278, 0.529, 0.327, 0.529, color="#334155", label=r"$z^{(L-1)}$", lx=0.302, ly=0.579)
    _arrow(ax, 0.278, 0.178, 0.327, 0.178, color="#047857", label=r"$\tilde{z}^{(l)}$", lx=0.302, ly=0.228)
    _arrow(ax, 0.502, 0.631, 0.502, 0.697, color="#b45309", label=r"$e^{out}$", lx=0.545, ly=0.664)
    _arrow(ax, 0.502, 0.427, 0.502, 0.348, color="#047857", ls="--", label=r"$\Delta\tilde{y}$", lx=0.545, ly=0.388)
    _arrow(ax, 0.678, 0.745, 0.727, 0.695, color="#b45309", label=r"$\Delta B_{\mathrm{err}}$", lx=0.703, ly=0.773)
    _arrow(ax, 0.678, 0.178, 0.727, 0.178, color="#047857", label=r"$\Delta B_{\mathrm{cov}}$", lx=0.703, ly=0.228)
    _arrow(ax, 0.862, 0.785, 0.678, 0.865, color="#4338ca", label=r"updated $B^{(l)}$", lx=0.815, ly=0.915, rad=0.22)

    out = FIG_DIR / "ddr_schematic.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out


def _curve_stats(runs: list[dict], hist_key: str):
    arr = np.array([r[hist_key] for r in runs], dtype=float)
    return np.arange(1, arr.shape[1] + 1), arr.mean(axis=0), arr.std(axis=0, ddof=0)


def build_main_results() -> Path:
    r98 = json.loads((EXP_DIR / "project_9_8_covariant_ddr" / "results_9_8_covariant.json").read_text(encoding="utf-8"))
    r912 = json.loads((EXP_DIR / "project_9_12_hardware_vision" / "results_9_12_hw_vision.json").read_text(encoding="utf-8"))
    r913 = json.loads((EXP_DIR / "project_9_13_audit_fixes" / "results_9_13_audit.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(
        1, 4, figsize=(7.6, 2.35),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.24, 1.02]},
    )
    fig.subplots_adjust(wspace=0.33, left=0.06, right=0.99, top=0.75, bottom=0.22)

    palette = {
        "DDR": "#1d4ed8",
        "DDR (w/o Cov)": "#f59e0b",
        "DFA": "#6b7280",
        "WT-DFA": "#059669",
    }

    # (A) Real SHD Curves
    ax = axes[0]
    shd_runs = r98["track_d_real_shd"]["runs"]
    ab_handles, ab_labels = [], []
    for key, label, ls in [
        ("sym_eprop", "WT-DFA", "--"),
        ("ddr_v4_cov", "DDR", "-"),
        ("ddr_v4", "DDR (w/o Cov)", "-."),
        ("dfa_fair", "DFA", ":"),
    ]:
        ep, m, s = _curve_stats(shd_runs[key], "acc_history")
        c = palette[label]
        (ln,) = ax.plot(ep, m, label=label, color=c, linestyle=ls, linewidth=1.6)
        ax.fill_between(ep, m - s, m + s, color=c, alpha=0.14, linewidth=0)
        ab_handles.append(ln)
        ab_labels.append(label)
    ax.set_title("(A) Real SHD (15 ep.)", fontsize=8.0, fontweight="bold", pad=6)
    ax.set_xlabel("Epoch", fontsize=7.2)
    ax.set_ylabel("Test Acc. (%)", fontsize=7.2)
    ax.set_xticks([3, 6, 9, 12, 15])
    ax.set_ylim(8, 72)
    ax.tick_params(labelsize=6.5)
    ax.grid(alpha=0.22, linewidth=0.5)

    # (B) SCFD Curves
    ax = axes[1]
    scfd_runs = r98["track_c_scfd"]["runs"]
    for key, label, ls in [
        ("ddr_v4_cov", "DDR", "-"),
        ("ddr_v4", "DDR (w/o Cov)", "-."),
        ("dfa_fair", "DFA", ":"),
    ]:
        ep, m, s = _curve_stats(scfd_runs[key], "test_acc_history")
        c = palette[label]
        ax.plot(ep, m, label=label, color=c, linestyle=ls, linewidth=1.6)
        ax.fill_between(ep, m - s, m + s, color=c, alpha=0.14, linewidth=0)
    ax.set_title("(B) 20-Class SCFD (12 ep.)", fontsize=8.0, fontweight="bold", pad=6)
    ax.set_xlabel("Epoch", fontsize=7.2)
    ax.set_xticks([2, 4, 6, 8, 10, 12])
    ax.set_ylim(15, 102)
    ax.tick_params(labelsize=6.5)
    ax.grid(alpha=0.22, linewidth=0.5)

    # Clean shared legend above (A)-(B): zero curve occlusion
    fig.legend(
        ab_handles, ab_labels,
        loc="upper center", bbox_to_anchor=(0.275, 0.99),
        ncol=4, fontsize=6.0, frameon=True, facecolor="white", edgecolor="#e5e7eb",
        handlelength=1.4, columnspacing=0.8, handletextpad=0.4, borderpad=0.25,
    )

    # (C) Real SHD Mechanism Isolation
    ax = axes[2]
    d_stats = r98["track_d_real_shd"]["stats"]
    e_shd = r98["track_e_controls"]["real_shd"]["stats"]
    n1a = r913["track_n1"]["n1a_eq2_vs_flush"]["stats"]
    bars = [
        ("DFA", d_stats["dfa_fair"]["final_mean"], d_stats["dfa_fair"]["final_std"], "#6b7280"),
        ("w/o Cov (m.)", e_shd["ddr_v4_matched"]["final_mean"], e_shd["ddr_v4_matched"]["final_std"], "#f59e0b"),
        ("w/o Err (1x)", e_shd["ddr_cov_only"]["final_mean"], e_shd["ddr_cov_only"]["final_std"], "#14b8a6"),
        ("w/o Err (step)", n1a["cov_only_step_flush"]["final_acc"]["mean"], n1a["cov_only_step_flush"]["final_acc"]["std"], "#0284c7"),
        ("DDR", d_stats["ddr_v4_cov"]["final_mean"], d_stats["ddr_v4_cov"]["final_std"], "#1d4ed8"),
        ("WT-DFA", d_stats["sym_eprop"]["final_mean"], d_stats["sym_eprop"]["final_std"], "#059669"),
    ]
    xs = np.arange(len(bars))
    ax.bar(
        xs, [b[1] for b in bars], yerr=[b[2] for b in bars],
        color=[b[3] for b in bars], width=0.66, capsize=2.0,
        error_kw=dict(lw=0.8), edgecolor="#1f2937", linewidth=0.4,
    )
    for idx, (x, b) in enumerate(zip(xs, bars)):
        y_off = 2.8 if idx == 4 else 1.4
        ax.text(x, b[1] + b[2] + y_off, f"{b[1]:.2f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([b[0] for b in bars], rotation=28, ha="right", fontsize=5.7)
    ax.set_ylim(0, 79)
    ax.set_title("(C) SHD Mechanism Isolation", fontsize=8.0, fontweight="bold", pad=6)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.grid(axis="y", alpha=0.22, linewidth=0.5)

    # (D) N-MNIST (60k/10k)
    ax = axes[3]
    nm = r912["track_m3_nmnist"]["stats"]
    methods = [
        ("DFA", "dfa_fair", "#6b7280"),
        ("w/o Cov", "ddr_v4", "#f59e0b"),
        ("DDR", "ddr_v4_cov", "#1d4ed8"),
        ("WT-DFA", "wt_dfa", "#059669"),
    ]
    x = np.arange(len(methods))
    w = 0.34
    ep1_m = [nm[k]["ep1_acc"]["mean"] for _, k, _ in methods]
    ep1_s = [nm[k]["ep1_acc"]["std"] for _, k, _ in methods]
    fin_m = [nm[k]["final_acc"]["mean"] for _, k, _ in methods]
    fin_s = [nm[k]["final_acc"]["std"] for _, k, _ in methods]
    h1 = ax.bar(x - w / 2, ep1_m, yerr=ep1_s, width=w, color="#cbd5e1", edgecolor="#475569", linewidth=0.4, capsize=1.8, error_kw=dict(lw=0.7), label="Ep. 1")
    h2 = ax.bar(x + w / 2, fin_m, yerr=fin_s, width=w, color=[c for _, _, c in methods], edgecolor="#1f2937", linewidth=0.4, capsize=1.8, error_kw=dict(lw=0.7), label="Final")
    for xi, fm, fs in zip(x, fin_m, fin_s):
        ax.text(xi + w / 2, fm + fs + 1.1, f"{fm:.2f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([m for m, _, _ in methods], rotation=20, ha="right", fontsize=6.1)
    ax.set_ylim(55, 106)
    ax.set_yticks([60, 75, 90, 100])
    # Diagonal axis-break slashes near bottom of truncated y-axis
    d_brk = 0.025
    ax.plot((-d_brk, +d_brk), (0.03 - d_brk, 0.03 + d_brk), transform=ax.transAxes, color="#111827", lw=1.0, clip_on=False)
    ax.plot((-d_brk, +d_brk), (0.06 - d_brk, 0.06 + d_brk), transform=ax.transAxes, color="#111827", lw=1.0, clip_on=False)
    ax.set_title("(D) N-MNIST (60k/10k)", fontsize=8.0, fontweight="bold", pad=6)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.grid(axis="y", alpha=0.22, linewidth=0.5)
    fig.legend(
        [h1, h2], ["Ep. 1", "Final (truncated y >= 55%)"],
        loc="upper center", bbox_to_anchor=(0.84, 0.99),
        ncol=2, fontsize=5.6, frameon=True, facecolor="white", edgecolor="#e5e7eb",
        handlelength=1.2, columnspacing=0.6, handletextpad=0.35, borderpad=0.25,
    )

    out = FIG_DIR / "ddr_main_results.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = build_schematic()
    p2 = build_main_results()
    print(f"Generated: {p1} ({p1.stat().st_size} bytes)")
    print(f"Generated: {p2} ({p2.stat().st_size} bytes)")
