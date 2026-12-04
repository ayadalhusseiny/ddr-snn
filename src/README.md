# `ddr_lab` Core Library (`src/ddr_lab/`)

PyTorch package for **Dynamic Dendritic Routing (DDR)** plasticity, spiking LIF neuron models, benchmark dataset loaders, and spectral/statistical diagnostics.

## Installation
```bash
pip install -e .
```
Editable installation lets `get_data_root()` locate `<repo_root>/datasets` automatically. For non-editable installs, export `DDR_DATA_DIR=/path/to/datasets` explicitly, or add `src/` to `PYTHONPATH` when running scripts standalone.

## Modules
* `ddr_lab.neurons`: Implements `lif_step`, piecewise-linear `proximity_gate`, strictly positive NMDA gate `smooth_nmda_gate` ($\psi(v,\vartheta)>0$), and `SurrogateSpike`.
* `ddr_lab.plasticity`:
  - `DDRRecurrentSNN` (class alias `DDRv4RecurrentSNN`): Arbitrary-depth $L$ RSNN with selectable gating (`gate_mode="v4"|"v3"`), feedback routing (`feedback_mode="auto"|"ddr"|"dfa"|"symmetric"`), Oja decorrelation (`oja_decorrelate`, `oja_scale_mode="legacy"|"tr_norm"|"gram_iso"`), elastic $\ell_2$ anchoring (`anchor_decay`), depth-scaled plasticity (`depth_scale_lr`), leaky readouts (`use_leaky_readout`), covariant readout centering (`cov_centering_mode="batch"|"tonic"|"uncentered"`, `tonic_beta`), row normalization (`cov_norm_mode="mean_row"|"per_row"`), update cadence (`feedback_update_cadence="per_step"|"batch_end"`), in-place weight/feedback quantization (`quantize_weights_and_feedback_`, `quantize_symmetric`), threshold homeostasis (`apply_threshold_homeostasis`), and recurrent Frobenius clipping (`max_rec_norm`).
  - `DDRv3RecurrentSNN`: Baseline momentum-buffered error-only model.
* `ddr_lab.data`: Exports `get_data_root()`, `get_mnist_loaders` (defaults to `download=False` from `get_data_root() / "mnist"`; accepts `--download` in `project_9_2`), `encode_progressive_temporal_mnist` (with optional frozen `torch.Generator`), `generate_temporal_xor`, `generate_cochlear_shd_digits`, `load_shd_split` (`count_mode="binary"|"counts"|"log1p"` plus optional fixed `time_scale`), `get_shd_loaders`, `load_nmnist_split` / `get_nmnist_loaders` (lazy `tonic` import and compact `uint8` voxel caching under `datasets/nmnist`), and `get_dvs128_loaders` (offline stub for user-supplied Figshare archives under `datasets/dvs128`). Official ZenkeLab SHD archives (`shd_train.h5`, `shd_test.h5`) go under `get_data_root() / "shd"`.
* `ddr_lab.analysis`: Computes `alignment_cosine`, `extract_feedback_tensors`, `svd_feedback_diagnostics` (against $B_0$ for DDR/DFA or explicit `ref_bs` such as $W_{\mathrm{eff}}(0)^\top$ for weight transport), `fit_depth_power_law`, and two-sided paired Student's $t$-tests (`paired_significance`).
