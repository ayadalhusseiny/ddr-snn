# Dynamic Dendritic Routing (DDR)

Reference PyTorch implementation, formal theory verification suite (`91/91` checks), vector figure generator, and 5-seed benchmark logs for **Dynamic Dendritic Routing (DDR)** in deep recurrent Spiking Neural Networks (SNNs).

## Method Summary

Local credit assignment blocks deep temporal recurrence. **DDR** resolves feedback anti-alignment in a single online pass without Backpropagation Through Time (BPTT), transpose weight transport ($W^T$), or alternating noise-perturbation cycles. Rather than relying on fixed random matrices or slow forward--backward weight decay, the update combines four mechanisms:

- **Smooth NMDA gating & recurrent cap:** A strictly positive Cauchy-rational gate ($\psi(v,\vartheta) > 0$) prevents silent-layer lockout, paired with recurrent Frobenius clipping ($\rho_{\max} = 2.5$) to stabilize multi-layer rollout.
- **Spike--readout innovation covariance ($\Delta B_{\mathrm{cov}}$):** Causal high-pass spike innovations correlate with centered readout innovations to drive sign-correcting feedback alignment at readout-adjacent layers once decorrelated.
- **Layer-local consolidation:** Column Oja decorrelation (`legacy`, `tr_norm`, `gram_iso`), normalized EMA momentum, and soft anchoring ($\lambda_a B_0$) keep feedback rows diverse on the sphere of radius $c$.
- **Streaming & edge quantization:** Within-sample causal `tonic` centering eliminates mini-batch dependencies for single-sample ($B=1$) online streaming and low-precision (`PTQ8`, `STE8`, zero-$v_t$ `MomSign`) execution.

## Repository Layout

```text
.
├── pyproject.toml
├── requirements.txt
├── src/
│   ├── README.md
│   └── ddr_lab/
│       ├── analysis/metrics.py       # Alignment cosine, effective rank, paired tests
│       ├── data/loaders.py           # XOR, MNIST, SCFD, SHD, N-MNIST, DVS128 stub
│       ├── neurons/lif.py            # LIF step, proximity_gate, smooth_nmda_gate
│       └── plasticity/ddr.py         # DDRRecurrentSNN / DDRv4RecurrentSNN & baselines
├── experiments/03_phase1_temporal_shd/
│   ├── README.md                     # Suite index & reproduction CLI flags
│   └── project_9_{1..3,5..14}_*/     # Controlled scripts (main.py) & JSON logs
└── papers/paper1_clean/
    └── generate_clean_figures.py     # Builds ddr_schematic.pdf & ddr_main_results.pdf
```

Each `project_9_*` folder bundles `main.py` alongside its reference `results_9_*.json` log. Figures and cross-checks therefore execute immediately without waiting on multi-hour CPU runs.

## Installation

Python `>= 3.10` is required:

```bash
pip install -e .
# Optional event-camera loader (N-MNIST) via tonic
pip install -e ".[vision]"
# Full environment (including pymupdf & tqdm)
pip install -r requirements.txt
```

Editable installation (`pip install -e .`) resolves `<repo_root>/datasets` automatically via `ddr_lab.data.get_data_root()`. For custom paths, set `DDR_DATA_DIR=/path/to/datasets` before invocation.

## Datasets

- **Temporal XOR & SCFD:** Synthesized deterministically inside `ddr_lab.data.loaders`.
- **MNIST:** Pre-stage binary files under `datasets/mnist/` or pass `--download` to `project_9_2`, `project_9_7`, or `project_9_8`.
- **Official Real SHD:** Download `shd_train.h5` and `shd_test.h5` from [ZenkeLab SHD](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/) and place them inside `datasets/shd/`.
- **Event-Camera N-MNIST:** Retrieved and voxel-cached automatically via `tonic` (`pip install -e ".[vision]"`) into `datasets/nmnist/`.

## Verification & Reproduction

1. **Formal & numerical theory suite (`91/91` checks):**
   ```bash
   python experiments/03_phase1_temporal_shd/project_9_9_theory_derivations/main.py
   ```
   Cross-checks `SymPy` symbolic derivations, Gaussian Stein quadrature, RK4 Lyapunov envelopes, finite-batch Bessel scaling, $4\times 10^6$-sample Monte-Carlo drift, and frozen-weight `PyTorch` trajectories.

2. **Five-seed paired benchmarks (XOR, MNIST, SCFD, Real SHD):**
   ```bash
   python experiments/03_phase1_temporal_shd/project_9_8_covariant_ddr/main.py
   ```
   Pass `--plot-only` to any benchmark script listed in `experiments/03_phase1_temporal_shd/README.md` to regenerate figures straight from stored `results_9_*.json` logs.

3. **Publication figures (`ddr_schematic.pdf` & `ddr_main_results.pdf`):**
   ```bash
   python papers/paper1_clean/generate_clean_figures.py
   ```
