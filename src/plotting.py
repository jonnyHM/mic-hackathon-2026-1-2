"""Plotting helpers with consistent styling for figures and slides."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from . import FIGURES_DIR


def show_images(images, titles=None, cmap="gray", ncols=None, size=3.5):
    """Show a list of 2D arrays side by side. Returns the figure."""
    images = [np.asarray(im) for im in images]
    n = len(images)
    ncols = ncols or n
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n:
            im = ax.imshow(images[i], cmap=cmap)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            if titles:
                ax.set_title(titles[i])
    fig.tight_layout()
    return fig


def save_fig(fig, name: str, dpi: int = 200):
    """Save to figures/<name>.png and .pdf (PDF for slides/paper)."""
    FIGURES_DIR.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"{name}.{ext}", dpi=dpi, bbox_inches="tight")
    return FIGURES_DIR / f"{name}.png"


def plot_benchmark(summary, metrics=("PSNR", "SSIM", "coverage_90", "uncertainty_vs_error_Pearson")):
    """Bar chart per damage label and method from run_baselines summary.csv (index: label, method)."""
    import pandas as pd

    s = summary.reset_index() if isinstance(summary.index, pd.MultiIndex) else summary
    labels = list(dict.fromkeys(s["label"]))
    methods = list(dict.fromkeys(s["method"]))
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.5 * len(metrics), 3.8), squeeze=False)
    width = 0.8 / len(methods)
    x = np.arange(len(labels))
    for ax, met in zip(axes[0], metrics):
        for k, m in enumerate(methods):
            v = s[s.method == m].set_index("label").reindex(labels)[met]
            ax.bar(x + (k - (len(methods) - 1) / 2) * width, v, width, label=m)
        if met == "coverage_90":
            ax.axhline(0.9, color="k", lw=1, ls="--")
        ax.set_xticks(x, labels, rotation=45, ha="right")
        ax.set_title(met)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_reconstruction_row(out_dir, name, methods):
    """Clean | damaged | each method's reconstruction and calibrated std, for one benchmark image."""
    from pathlib import Path

    out_dir = Path(out_dir)
    stem = name.split("__")[0]
    clean = np.load(out_dir / "clean" / f"{stem}.npy")
    scarred = np.load(out_dir / "scarred" / f"{name}.npy")
    recs = [np.load(out_dir / "recon" / m / f"{name}.npy") for m in methods]
    stds = [np.load(out_dir / "std" / m / f"{name}.npy") for m in methods]
    n = 2 + len(methods)
    fig, ax = plt.subplots(2, n, figsize=(3 * n, 5.2), squeeze=False)
    for a in ax.flat:
        a.axis("off")
    ax[0, 0].imshow(clean, cmap="gray"); ax[0, 0].set_title("clean")
    ax[0, 1].imshow(scarred, cmap="gray"); ax[0, 1].set_title(name.split("__")[1])
    vmax = max(float(s.max()) for s in stds) or 1.0
    for k, m in enumerate(methods):
        ax[0, 2 + k].imshow(recs[k], cmap="gray", vmin=clean.min(), vmax=clean.max())
        ax[0, 2 + k].set_title(m)
        im = ax[1, 2 + k].imshow(stds[k], cmap="magma", vmin=0, vmax=vmax)
        ax[1, 2 + k].set_title(f"{m} std")
    ax[1, 0].imshow(np.abs(recs[0] - clean), cmap="magma", vmin=0, vmax=vmax)
    ax[1, 0].set_title(f"|error| {methods[0]}")
    fig.colorbar(im, ax=ax[1, -1], fraction=0.046)
    fig.tight_layout()
    return fig
