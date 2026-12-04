"""
Unified dataset paths, spike encoders, and Phase-1 neuromorphic data interfaces.
"""

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms


def get_data_root() -> Path:
    """
    Resolve the central datasets directory.

    Honors the DDR_DATA_DIR environment variable if set; otherwise defaults
    to `<repo_root>/datasets`.
    """
    env_dir = os.environ.get("DDR_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return Path(__file__).resolve().parents[3] / "datasets"


def get_mnist_loaders(
    train_samples: int | None = 6400,
    test_samples: int | None = None,
    batch_size: int = 64,
    download: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """Load Spiking-ready MNIST train/test splits from `<DATA_ROOT>/mnist`."""
    mnist_root = get_data_root() / "mnist"
    trans = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    try:
        full_train = torchvision.datasets.MNIST(
            root=str(mnist_root), train=True, download=download, transform=trans
        )
        full_test = torchvision.datasets.MNIST(
            root=str(mnist_root), train=False, download=download, transform=trans
        )
    except RuntimeError as exc:
        if not download:
            raise RuntimeError(
                f"MNIST dataset not found under '{mnist_root}' with download=False. "
                "Place the raw/processed MNIST files under `<DATA_ROOT>/mnist` "
                "(set DDR_DATA_DIR if installed non-editably), or pass `download=True` / `--download`."
            ) from exc
        raise

    train_ds = Subset(full_train, range(train_samples)) if train_samples else full_train
    test_ds = Subset(full_test, range(test_samples)) if test_samples else full_test

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=max(batch_size, 128), shuffle=False)
    return train_loader, test_loader


def encode_poisson_spikes(images: torch.Tensor, num_steps: int = 15) -> torch.Tensor:
    """Encode normalized MNIST images [B, 1, 28, 28] into Poisson spikes [B, T, 784]."""
    batch_size = images.shape[0]
    flat = images.view(batch_size, -1)
    prob = torch.clamp((flat + 0.5) / 2.5, 0.05, 0.85)
    return (torch.rand(batch_size, num_steps, flat.shape[1], device=images.device) < prob.unsqueeze(1)).float()


def generate_temporal_xor(
    batch_size: int = 64,
    num_steps: int = 20,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate the Temporal XOR cue-delay benchmark (5 input channels, 2 classes)."""
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
    inputs = torch.zeros(batch_size, num_steps, 5)
    targets = torch.zeros(batch_size, dtype=torch.long)

    for b in range(batch_size):
        a = int(rng.integers(0, 2))
        c = int(rng.integers(0, 2))
        targets[b] = a ^ c
        t1 = int(rng.integers(2, 5))
        t2 = int(rng.integers(7, 10))
        inputs[b, t1 : t1 + 2, 0 if a else 1] = 1.0
        inputs[b, t2 : t2 + 2, 2 if c else 3] = 1.0

    inputs[:, 14:, 4] = 1.0
    return inputs, targets


def encode_progressive_temporal_mnist(
    images: torch.Tensor,
    num_steps: int = 16,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """
    Downsample [B, 1, 28, 28] MNIST images to 14x14 (196 channels) and encode into
    progressive row-latency Poisson spike trains [B, T, 196].
    """
    batch_size = images.shape[0]
    pooled = torch.nn.functional.avg_pool2d(images, 2, 2).view(batch_size, 196)
    prob = torch.clamp((pooled + 0.5) / 2.5, 0.03, 0.85)
    t_grid = torch.arange(num_steps, device=images.device).float().view(1, num_steps, 1)
    row_idx = (torch.arange(196, device=images.device) // 14).float().view(1, 1, 196) / 13.0
    env = torch.exp(
        -0.5 * ((t_grid / max(1, num_steps - 1) - (0.15 + 0.55 * row_idx)) / 0.35) ** 2
    )
    spikes = (
        torch.rand(batch_size, num_steps, 196, device=images.device, generator=generator)
        < (prob.unsqueeze(1) * (0.35 + 0.65 * env))
    ).float()
    return spikes


def _load_shd_hdf5(
    h5_path: Path,
    max_samples: int | None,
    num_steps: int,
    n_channels: int,
    seed: int = 42,
    count_mode: str = "binary",
    time_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bin raw event arrays from an SHD HDF5 split into dense [N, T, C] spike tensors."""
    import h5py

    with h5py.File(str(h5_path), "r") as f:
        times_ds = f["spikes"]["times"]
        units_ds = f["spikes"]["units"]
        labels_ds = f["labels"]
        n_full = len(labels_ds)
        indices = np.arange(n_full)
        if max_samples is not None and max_samples < n_full:
            rng = np.random.default_rng(seed)
            indices = np.sort(rng.choice(n_full, size=max_samples, replace=False))
        n_total = len(indices)
        X = np.zeros((n_total, num_steps, n_channels), dtype=np.float32)
        y = np.asarray(labels_ds[indices], dtype=np.int64)
        for out_i, src_i in enumerate(indices):
            t_arr = np.asarray(times_ds[src_i], dtype=np.float32)
            u_arr = np.asarray(units_ds[src_i], dtype=np.int64)
            if t_arr.size == 0:
                continue
            t_scale = max(float(t_arr.max()), 1e-3) if time_scale is None else float(time_scale)
            t_bins = np.clip((t_arr / t_scale * (num_steps - 1)).astype(np.int64), 0, num_steps - 1)
            c_bins = np.clip((u_arr * n_channels // 700).astype(np.int64), 0, n_channels - 1)
            if count_mode in {"counts", "log1p"}:
                np.add.at(X[out_i], (t_bins, c_bins), 1.0)
            else:
                X[out_i, t_bins, c_bins] = 1.0
        if count_mode == "log1p":
            denom = np.float32(np.log1p(8.0))
            X = (np.log1p(X) / denom).astype(np.float32, copy=False)
        elif count_mode == "counts":
            max_c = max(float(X.max()), 1.0)
            X = (X / np.float32(min(max_c, 5.0))).astype(np.float32, copy=False)
    return torch.from_numpy(X).float(), torch.from_numpy(y).long()


def _resolve_shd_file(split: str) -> Path:
    """Resolve canonical `<DATA_ROOT>/shd/shd_<split>.h5` with legacy uppercase fallback."""
    shd_file = "shd_train.h5" if split == "train" else "shd_test.h5"
    data_root = get_data_root()
    canonical = data_root / "shd" / shd_file
    if canonical.exists():
        return canonical
    legacy_upper = data_root / "SHD" / shd_file
    if legacy_upper.exists():
        return legacy_upper
    return canonical


def generate_cochlear_shd_digits(
    n_samples: int = 1600,
    num_steps: int = 25,
    n_channels: int = 70,
    n_classes: int = 20,
    seed: int = 10,
    split: str = "train",
    use_real_if_available: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate 20-class Synthetic Cochlear Formant Digits (SCFD) [N, T, n_channels].

    By default generates the controlled synthetic SCFD benchmark (`use_real_if_available=False`)
    so results stay decoupled from disk downloads; pass `use_real_if_available=True` or call
    `load_shd_split` / `get_shd_loaders` to load real Spiking Heidelberg Digits (SHD).
    """
    if use_real_if_available:
        candidate = _resolve_shd_file(split)
        if candidate.exists():
            return _load_shd_hdf5(candidate, n_samples, num_steps, n_channels, seed=seed)

    rng = np.random.RandomState(seed)
    X = np.zeros((n_samples, num_steps, n_channels), dtype=np.float32)
    y = rng.randint(0, n_classes, size=n_samples)
    t_grid = np.linspace(0, 1, num_steps)
    f1_start = np.linspace(6, 62, n_classes)
    f1_end = (f1_start + np.arange(n_classes) * 11 + 9) % 58 + 6
    f2_start = (f1_start * 1.7 + 13) % 58 + 6
    f2_end = (f2_start + 37 - np.arange(n_classes) * 7) % 58 + 6
    ch_idx = np.arange(n_channels)[None, :]

    for i in range(n_samples):
        c = y[i]
        jitter = rng.normal(0, 1.2)
        traj1 = f1_start[c] + (f1_end[c] - f1_start[c]) * t_grid + jitter
        traj2 = f2_start[c] + (f2_end[c] - f2_start[c]) * (t_grid ** 1.3) - jitter
        env1 = np.exp(-0.5 * ((ch_idx - traj1[:, None]) / 2.4) ** 2)
        env2 = 0.8 * np.exp(-0.5 * ((ch_idx - traj2[:, None]) / 2.4) ** 2)
        temp_mod = (
            0.55
            + 0.45 * np.sin(2 * np.pi * ((c % 4 + 1) * 0.5 * t_grid + (c // 4) * 0.2))[:, None]
        )
        prob = np.clip((env1 + env2) * temp_mod * 0.60 + 0.02, 0.015, 0.88)
        X[i] = (rng.rand(num_steps, n_channels) < prob).astype(np.float32)

    return torch.from_numpy(X), torch.from_numpy(y).long()


generate_scfd = generate_cochlear_shd_digits


def load_shd_split(
    split: str = "train",
    num_steps: int = 25,
    n_channels: int = 70,
    max_samples: int | None = None,
    seed: int = 42,
    count_mode: str = "binary",
    time_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load real Spiking Heidelberg Digits (SHD) HDF5 split into binned tensors."""
    if split not in {"train", "test"}:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    shd_path = _resolve_shd_file(split)
    if not shd_path.exists():
        raise FileNotFoundError(
            f"Real SHD file not found at {shd_path}. Place shd_train.h5 and shd_test.h5 in {get_data_root() / 'shd'}."
        )
    return _load_shd_hdf5(
        shd_path,
        max_samples=max_samples,
        num_steps=num_steps,
        n_channels=n_channels,
        seed=seed,
        count_mode=count_mode,
        time_scale=time_scale,
    )


def get_shd_loaders(
    num_steps: int = 25,
    n_channels: int = 70,
    batch_size: int = 64,
    max_train: int | None = None,
    max_test: int | None = None,
    seed: int = 42,
    count_mode: str = "binary",
    time_scale: float | None = None,
) -> tuple[DataLoader, DataLoader]:
    """Return PyTorch DataLoaders for real Spiking Heidelberg Digits (SHD)."""
    from torch.utils.data import TensorDataset

    X_tr, y_tr = load_shd_split("train", num_steps, n_channels, max_train, seed, count_mode, time_scale)
    X_te, y_te = load_shd_split("test", num_steps, n_channels, max_test, seed + 1, count_mode, time_scale)
    return (
        DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True),
        DataLoader(TensorDataset(X_te, y_te), batch_size=max(batch_size, 128), shuffle=False),
    )


def load_nmnist_split(
    split: str = "train",
    num_steps: int = 20,
    spatial_pool: int = 2,
    first_saccade_only: bool = False,
    stabilize: bool = False,
    max_samples: int | None = None,
    seed: int = 42,
    count_mode: str = "log1p",
    download: bool = False,
    use_cache: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Load real neuromorphic N-MNIST event-camera recordings via `tonic` into `[N, T, C]`.

    Uses lazy `tonic` import so core `ddr_lab` workflows remain zero-dependency. Caches
    raw quantized `uint8` voxel counts under `<DATA_ROOT>/nmnist` for rapid reloads.
    """
    if split not in {"train", "test"}:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    if spatial_pool < 1 or 34 % spatial_pool != 0:
        raise ValueError(f"spatial_pool must divide 34 cleanly, got {spatial_pool}")

    nmnist_root = get_data_root() / "nmnist"
    side = 34 // spatial_pool
    n_channels = 2 * side * side
    cache_path = nmnist_root / (
        f"cache_{split}_T{num_steps}_p{spatial_pool}_sacc{int(first_saccade_only)}_stab{int(stabilize)}.pt"
    )

    if use_cache and cache_path.exists():
        payload = torch.load(str(cache_path), map_location="cpu", weights_only=True)
        X_counts = payload["X_counts"]
        y_all = payload["y"]
    else:
        try:
            import tonic
        except ImportError as exc:
            raise ImportError(
                "Install `tonic>=1.4.0` to load real event-camera N-MNIST into `<DATA_ROOT>/nmnist`."
            ) from exc

        cls_dir = nmnist_root / "NMNIST"
        folder_name = tonic.datasets.NMNIST.train_folder if split == "train" else tonic.datasets.NMNIST.test_folder
        zip_name = tonic.datasets.NMNIST.train_filename if split == "train" else tonic.datasets.NMNIST.test_filename
        has_extracted = (cls_dir / folder_name).is_dir() and any((cls_dir / folder_name).rglob("*.bin"))
        zip_path = cls_dir / zip_name
        has_zip = zip_path.is_file()
        if not has_extracted and not has_zip and not download:
            raise FileNotFoundError(
                f"N-MNIST {split} files not found under '{nmnist_root}'. "
                "Place archive/folder under `<DATA_ROOT>/nmnist` or pass `download=True`."
            )

        def _bin_events_to_sample(ev: np.ndarray) -> np.ndarray:
            sample_counts = np.zeros((num_steps, n_channels), dtype=np.int32)
            if ev.size == 0:
                return sample_counts.astype(np.uint8)
            t_ev = ev["t"].astype(np.float64)
            t0 = float(t_ev.min())
            span = max(float(t_ev.max()) - t0, 1.0)
            t_bins = np.clip(((t_ev - t0) / span * (num_steps - 1)).astype(np.int64), 0, num_steps - 1)
            x_bins = np.clip(ev["x"].astype(np.int64) // spatial_pool, 0, side - 1)
            y_bins = np.clip(ev["y"].astype(np.int64) // spatial_pool, 0, side - 1)
            p_bins = np.clip(ev["p"].astype(np.int64), 0, 1)
            c_bins = (p_bins * side + y_bins) * side + x_bins
            np.add.at(sample_counts, (t_bins, c_bins), 1)
            return np.clip(sample_counts, 0, 255).astype(np.uint8)

        if has_zip and not first_saccade_only and not stabilize:
            import zipfile
            import tonic.io

            with zipfile.ZipFile(str(zip_path), "r") as zf:
                entries = sorted(n for n in zf.namelist() if n.endswith(".bin"))
                n_full = len(entries)
                X_arr = np.zeros((n_full, num_steps, n_channels), dtype=np.uint8)
                y_arr = np.empty(n_full, dtype=np.int64)
                for i, name in enumerate(entries):
                    y_arr[i] = int(name.rsplit("/", 2)[-2])
                    with zf.open(name, "r") as fp:
                        ev = tonic.io.read_mnist_file(fp, tonic.datasets.NMNIST.dtype, is_stream=True)
                    X_arr[i] = _bin_events_to_sample(ev)
        else:
            ds = tonic.datasets.NMNIST(
                save_to=str(nmnist_root),
                train=(split == "train"),
                first_saccade_only=first_saccade_only,
                stabilize=stabilize,
            )
            n_full = len(ds)
            X_arr = np.zeros((n_full, num_steps, n_channels), dtype=np.uint8)
            y_arr = np.empty(n_full, dtype=np.int64)
            for i in range(n_full):
                ev, lbl = ds[i]
                y_arr[i] = int(lbl)
                X_arr[i] = _bin_events_to_sample(ev)
        X_counts = torch.from_numpy(X_arr)
        y_all = torch.from_numpy(y_arr)
        if use_cache:
            nmnist_root.mkdir(parents=True, exist_ok=True)
            torch.save({"X_counts": X_counts, "y": y_all}, str(cache_path))

    if max_samples is not None and max_samples < len(y_all):
        rng = np.random.default_rng(seed)
        per_cls = max(1, max_samples // 10)
        chosen: list[np.ndarray] = []
        y_np = y_all.numpy()
        for cls in range(10):
            cls_idx = np.flatnonzero(y_np == cls)
            take = min(per_cls, len(cls_idx))
            chosen.append(rng.choice(cls_idx, size=take, replace=False))
        idx = np.sort(np.concatenate(chosen))[:max_samples]
        X_counts = X_counts[idx]
        y_all = y_all[idx]

    if count_mode == "log1p":
        X_out = torch.log1p(X_counts.float()) / float(np.log1p(8.0))
    elif count_mode == "counts":
        X_out = X_counts.float() / 5.0
    else:
        X_out = (X_counts > 0).float()
    return X_out, y_all.long()


def get_nmnist_loaders(
    num_steps: int = 20,
    spatial_pool: int = 2,
    batch_size: int = 128,
    max_train: int | None = None,
    max_test: int | None = None,
    seed: int = 42,
    count_mode: str = "log1p",
    first_saccade_only: bool = False,
    download: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """Return PyTorch DataLoaders for real neuromorphic event-camera N-MNIST."""
    from torch.utils.data import TensorDataset

    X_tr, y_tr = load_nmnist_split(
        "train",
        num_steps=num_steps,
        spatial_pool=spatial_pool,
        first_saccade_only=first_saccade_only,
        max_samples=max_train,
        seed=seed,
        count_mode=count_mode,
        download=download,
    )
    X_te, y_te = load_nmnist_split(
        "test",
        num_steps=num_steps,
        spatial_pool=spatial_pool,
        first_saccade_only=first_saccade_only,
        max_samples=max_test,
        seed=seed + 1,
        count_mode=count_mode,
        download=download,
    )
    gen = torch.Generator().manual_seed(seed)
    return (
        DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True, generator=gen),
        DataLoader(TensorDataset(X_te, y_te), batch_size=max(batch_size, 256), shuffle=False),
    )


def get_dvs128_loaders(
    num_steps: int = 20,
    spatial_pool: int = 4,
    batch_size: int = 32,
    max_train: int | None = None,
    max_test: int | None = None,
    seed: int = 42,
    count_mode: str = "log1p",
    download: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """Return binned DataLoaders for DVS128 Gesture when local non-WAF archives are placed in `<DATA_ROOT>/dvs128`."""
    from torch.utils.data import TensorDataset

    if spatial_pool < 1 or 128 % spatial_pool != 0:
        raise ValueError(f"spatial_pool must divide 128 cleanly, got {spatial_pool}")
    if count_mode not in {"binary", "counts", "log1p"}:
        raise ValueError(f"count_mode must be 'binary', 'counts', or 'log1p', got {count_mode!r}")

    try:
        import tonic
    except ImportError as exc:
        raise ImportError(
            "Install `tonic>=1.4.0` to load DVS128 Gesture into `<DATA_ROOT>/dvs128`."
        ) from exc

    dvs_root = get_data_root() / "dvs128"
    if not download and not dvs_root.exists():
        raise FileNotFoundError(
            f"DVS128 Gesture archive not found under '{dvs_root}'. Upstream Figshare mirrors gate automated downloads behind an interactive WAF challenge; place the verified archive manually under '{dvs_root}' before calling `get_dvs128_loaders`."
        )

    side = 128 // spatial_pool
    n_channels = 2 * side * side

    def _bin_ds(ds: Any, limit: int | None) -> tuple[torch.Tensor, torch.Tensor]:
        n_items = len(ds) if limit is None else min(len(ds), limit)
        X_arr = np.zeros((n_items, num_steps, n_channels), dtype=np.uint8)
        y_arr = np.empty(n_items, dtype=np.int64)
        for i in range(n_items):
            ev, lbl = ds[i]
            y_arr[i] = int(lbl)
            sample = np.zeros((num_steps, n_channels), dtype=np.int32)
            if ev.size > 0:
                t_ev = ev["t"].astype(np.float64)
                t0 = float(t_ev.min())
                span = max(float(t_ev.max()) - t0, 1.0)
                t_bins = np.clip(((t_ev - t0) / span * (num_steps - 1)).astype(np.int64), 0, num_steps - 1)
                x_bins = np.clip(ev["x"].astype(np.int64) // spatial_pool, 0, side - 1)
                y_bins = np.clip(ev["y"].astype(np.int64) // spatial_pool, 0, side - 1)
                p_bins = np.clip(ev["p"].astype(np.int64), 0, 1)
                c_bins = (p_bins * side + y_bins) * side + x_bins
                np.add.at(sample, (t_bins, c_bins), 1)
            X_arr[i] = np.clip(sample, 0, 255).astype(np.uint8)
        X_t = torch.from_numpy(X_arr)
        if count_mode == "log1p":
            X_f = torch.log1p(X_t.float()) / float(np.log1p(8.0))
        elif count_mode == "counts":
            X_f = X_t.float() / 5.0
        else:
            X_f = (X_t > 0).float()
        return X_f, torch.from_numpy(y_arr).long()

    ds_tr = tonic.datasets.DVSGesture(save_to=str(dvs_root), train=True)
    ds_te = tonic.datasets.DVSGesture(save_to=str(dvs_root), train=False)
    X_tr, y_tr = _bin_ds(ds_tr, max_train)
    X_te, y_te = _bin_ds(ds_te, max_test)
    gen = torch.Generator().manual_seed(seed)
    return (
        DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True, generator=gen),
        DataLoader(TensorDataset(X_te, y_te), batch_size=max(batch_size, 64), shuffle=False),
    )


def generate_spike_latency_yinyang(
    num_samples: int = 1600,
    num_steps: int = 24,
    n_channels_per_coord: int = 10,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate the 3-class continuous-time Spike-Latency Yin-Yang benchmark
    (adapted from Goeltz et al. 2021 / Wunderlich & Pehle 2021 EventProp).

    Each sample (x, y) in the unit disc is encoded into 4 * n_channels_per_coord
    population latency channels over `num_steps` timesteps with sub-grid arrival
    precision, testing exact spike-time sensitivity (`phi_ift` and `delta_tau`).
    """
    rng = np.random.default_rng(seed)
    n_in = 4 * n_channels_per_coord
    X = np.zeros((num_samples, num_steps, n_in), dtype=np.float32)
    Y = np.zeros(num_samples, dtype=np.int64)

    r_big = 0.5
    r_small = 0.15
    centers = np.linspace(0.08, 0.92, n_channels_per_coord, dtype=np.float32)
    t_min, t_max = 1.5, float(max(num_steps - 8, 8))

    count_per_class = [0, 0, 0]
    target_per_class = (num_samples // 3) + 2
    idx = 0
    while idx < num_samples:
        px = float(rng.uniform(-r_big, r_big))
        py = float(rng.uniform(-r_big, r_big))
        if px * px + py * py > r_big * r_big:
            continue
        dist_right = np.sqrt((px - 0.0) ** 2 + (py - 0.25) ** 2)
        dist_left = np.sqrt((px - 0.0) ** 2 + (py + 0.25) ** 2)
        if dist_right <= r_small or dist_left <= r_small:
            cls = 2  # Dots
        elif dist_right <= 0.25:
            cls = 0  # Yin
        elif dist_left <= 0.25:
            cls = 1  # Yang
        else:
            cls = 0 if px > 0.0 else 1

        if count_per_class[cls] >= target_per_class and min(count_per_class) < target_per_class:
            continue
        count_per_class[cls] += 1
        Y[idx] = cls

        u = (px + r_big) / (2.0 * r_big)
        v = (py + r_big) / (2.0 * r_big)
        coords = [u, v, 1.0 - u, 1.0 - v]
        for c_i, val in enumerate(coords):
            for m_i, c_pref in enumerate(centers):
                ch = c_i * n_channels_per_coord + m_i
                dist = abs(val - float(c_pref))
                cont_t = t_min + (t_max - t_min) * np.clip(dist * 1.45 + rng.normal(0.0, 0.015), 0.0, 1.0)
                t_bin = int(np.clip(np.floor(cont_t), 1, num_steps - 6))
                frac = float(1.0 - (cont_t - np.floor(cont_t)))
                if dist < 0.36:
                    X[idx, t_bin, ch] = 0.85 + 0.65 * frac
                    if t_bin + 1 < num_steps - 5 and frac > 0.45:
                        X[idx, t_bin + 1, ch] = 0.45 * frac
        idx += 1

    perm = rng.permutation(num_samples)
    return torch.from_numpy(X[perm]), torch.from_numpy(Y[perm])


def generate_dvs_gesture_streams(
    num_samples: int = 1320,
    num_steps: int = 20,
    spatial_size: int = 16,
    n_classes: int = 11,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate deterministic 11-class event-camera gesture streams (DVS-SynthGesture-11)
    with dual ON/OFF polarity channels (2 * spatial_size^2 channels over `num_steps`).

    Models asynchronous moving edges where leading wavefronts emit ON (+1) events and
    trailing wavefronts emit OFF (-1) events across 11 gesture trajectories.
    """
    rng = np.random.default_rng(seed)
    n_pix = spatial_size * spatial_size
    n_in = 2 * n_pix
    X = np.zeros((num_samples, num_steps, n_in), dtype=np.float32)
    Y = np.zeros(num_samples, dtype=np.int64)

    grid_y, grid_x = np.meshgrid(
        np.linspace(-1.0, 1.0, spatial_size, dtype=np.float32),
        np.linspace(-1.0, 1.0, spatial_size, dtype=np.float32),
        indexing="ij",
    )

    for i in range(num_samples):
        cls = i % n_classes
        Y[i] = cls
        phase0 = float(rng.uniform(0.0, 0.45))
        speed = float(rng.uniform(0.88, 1.14))
        ox = float(rng.normal(0.0, 0.10))
        oy = float(rng.normal(0.0, 0.10))
        prev_frame = np.zeros((spatial_size, spatial_size), dtype=np.float32)

        for t in range(num_steps):
            tau = speed * (t / float(max(num_steps - 1, 1))) + phase0
            if cls == 0:  # Hand clap (symmetric horizontal convergence)
                cx1, cy1 = -0.65 + 0.55 * np.sin(np.pi * tau) + ox, oy
                cx2, cy2 = 0.65 - 0.55 * np.sin(np.pi * tau) + ox, oy
                frame = np.exp(-((grid_x - cx1) ** 2 + (grid_y - cy1) ** 2) / 0.11) + np.exp(
                    -((grid_x - cx2) ** 2 + (grid_y - cy2) ** 2) / 0.11
                )
            elif cls == 1:  # Right hand wave
                cx, cy = 0.35 + 0.42 * np.sin(2.2 * np.pi * tau) + ox, -0.20 + 0.25 * tau + oy
                frame = np.exp(-((grid_x - cx) ** 2 + (grid_y - cy) ** 2) / 0.12)
            elif cls == 2:  # Left hand wave
                cx, cy = -0.35 - 0.42 * np.sin(2.2 * np.pi * tau) + ox, -0.20 + 0.25 * tau + oy
                frame = np.exp(-((grid_x - cx) ** 2 + (grid_y - cy) ** 2) / 0.12)
            elif cls == 3:  # Right arm CW circle
                ang = 2.0 * np.pi * tau
                cx, cy = 0.25 + 0.48 * np.cos(ang) + ox, 0.48 * np.sin(ang) + oy
                frame = np.exp(-((grid_x - cx) ** 2 + (grid_y - cy) ** 2) / 0.12)
            elif cls == 4:  # Right arm CCW circle
                ang = -2.0 * np.pi * tau
                cx, cy = 0.25 + 0.48 * np.cos(ang) + ox, 0.48 * np.sin(ang) + oy
                frame = np.exp(-((grid_x - cx) ** 2 + (grid_y - cy) ** 2) / 0.12)
            elif cls == 5:  # Left arm CW circle
                ang = 2.0 * np.pi * tau + 0.5 * np.pi
                cx, cy = -0.25 + 0.48 * np.cos(ang) + ox, 0.48 * np.sin(ang) + oy
                frame = np.exp(-((grid_x - cx) ** 2 + (grid_y - cy) ** 2) / 0.12)
            elif cls == 6:  # Left arm CCW circle
                ang = -2.0 * np.pi * tau + 0.5 * np.pi
                cx, cy = -0.25 + 0.48 * np.cos(ang) + ox, 0.48 * np.sin(ang) + oy
                frame = np.exp(-((grid_x - cx) ** 2 + (grid_y - cy) ** 2) / 0.12)
            elif cls == 7:  # Arm roll (vertical figure-8)
                cx, cy = 0.50 * np.sin(2.0 * np.pi * tau) + ox, 0.45 * np.sin(4.0 * np.pi * tau) + oy
                frame = np.exp(-((grid_x - cx) ** 2 + (grid_y - cy) ** 2) / 0.12)
            elif cls == 8:  # Air drums (alternating vertical strikes)
                cy1 = -0.5 + 0.9 * abs(np.sin(2.0 * np.pi * tau)) + oy
                cy2 = -0.5 + 0.9 * abs(np.cos(2.0 * np.pi * tau)) + oy
                frame = np.exp(-((grid_x + 0.35 - ox) ** 2 + (grid_y - cy1) ** 2) / 0.11) + np.exp(
                    -((grid_x - 0.35 - ox) ** 2 + (grid_y - cy2) ** 2) / 0.11
                )
            elif cls == 9:  # Air guitar (diagonal strumming)
                s = 0.55 * np.sin(2.6 * np.pi * tau)
                cx, cy = s + ox, -0.8 * s + oy
                frame = np.exp(-((grid_x - cx) ** 2 + (grid_y - cy) ** 2) / 0.12)
            else:  # Radial expansion / contraction
                rad = 0.22 + 0.48 * abs(np.sin(1.6 * np.pi * tau))
                r_grid = np.sqrt((grid_x - ox) ** 2 + (grid_y - oy) ** 2)
                frame = np.exp(-((r_grid - rad) ** 2) / 0.04)

            if t > 0:
                diff = frame - prev_frame
                on_ev = np.clip((diff - 0.06) * 2.4, 0.0, 1.5)
                off_ev = np.clip((-diff - 0.06) * 2.4, 0.0, 1.5)
                noise_on = (rng.random((spatial_size, spatial_size)) < 0.015).astype(np.float32) * 0.35
                noise_off = (rng.random((spatial_size, spatial_size)) < 0.015).astype(np.float32) * 0.35
                X[i, t, :n_pix] = (on_ev + noise_on).reshape(-1)
                X[i, t, n_pix:] = (off_ev + noise_off).reshape(-1)
            prev_frame = frame

    perm = rng.permutation(num_samples)
    return torch.from_numpy(X[perm]), torch.from_numpy(Y[perm])

