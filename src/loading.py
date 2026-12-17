"""Data loading: microscopy files via SciFiReaders, plain images, and a synthetic test image."""
from __future__ import annotations

from pathlib import Path

import numpy as np

# SciFiReaders readers whose .read() returns a dict {key: sidpy.Dataset}
_SCIFI_READERS = {
    ".dm3": "DMReader",
    ".dm4": "DMReader",
    ".emd": "EMDReader",
    ".mrc": "MRCReader",
    ".h5": "NSIDReader",
    ".hdf5": "NSIDReader",
}


def load_datasets(path: str | Path) -> dict:
    """Read a microscopy file with SciFiReaders.

    Returns a dict {key: sidpy.Dataset}. A sidpy.Dataset behaves like a numpy/dask
    array and carries axes (with units) in `.x`, `.y` etc. and metadata in
    `.metadata` / `.original_metadata`.
    """
    import SciFiReaders

    path = Path(path)
    name = _SCIFI_READERS.get(path.suffix.lower())
    if name is None:
        raise ValueError(f"No SciFiReaders reader mapped for {path.suffix}; add one to _SCIFI_READERS")
    reader = getattr(SciFiReaders, name)(str(path))
    datasets = reader.read()
    if not isinstance(datasets, dict):  # some readers return a single dataset or a list
        datasets = dict(enumerate(datasets if isinstance(datasets, list) else [datasets]))
    return datasets


def load_image(path: str | Path, key=None) -> np.ndarray:
    """Load one 2D/ND array as float32 numpy from .npy, .png/.jpg/.tif or any SciFiReaders format."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path).astype(np.float32)
    if suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
        from skimage import io
        return io.imread(path).astype(np.float32)
    datasets = load_datasets(path)
    key = key if key is not None else next(iter(datasets))
    return np.asarray(datasets[key]).astype(np.float32)


def normalize(image: np.ndarray) -> np.ndarray:
    """Scale to [0, 1]."""
    lo, hi = np.min(image), np.max(image)
    return (image - lo) / (hi - lo + 1e-12)


def make_synthetic_lattice(
    size: int = 256,
    spacing: float = 12.0,
    atom_sigma: float = 2.0,
    noise: float = 0.2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Square lattice of Gaussian 'atom columns' plus Gaussian noise.

    Stand-in for an atomic-resolution HAADF-STEM image so the notebooks run
    before the real data is available. Returns (clean, noisy); clean is in [0, 1],
    noisy is clean + Gaussian noise with standard deviation `noise`.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    clean = np.zeros((size, size), np.float32)
    centers = np.arange(spacing / 2, size, spacing)
    for cy in centers:
        for cx in centers:
            jitter = rng.normal(0, 0.5, 2)
            clean += np.exp(-((xx - cx - jitter[0]) ** 2 + (yy - cy - jitter[1]) ** 2) / (2 * atom_sigma**2))
    clean = normalize(clean)
    noisy = clean + rng.normal(0, noise, clean.shape).astype(np.float32)
    return clean, noisy
