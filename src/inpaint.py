"""Baseline inpainting methods with per-pixel uncertainty for challenge 1.2.

Every method has the signature  f(image, mask, prev=None) -> (recon, raw_sigma)
  image : 2D float array, values at mask==True are ignored
  mask  : 2D bool, True = missing
  prev  : previous frame of the same sequence (2D float) or None
Measured pixels are returned unchanged. raw_sigma is an uncalibrated per-pixel std; multiply it
by the factor from `conformal_scale` (fitted on held-out frames) to get calibrated 90 % intervals.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

Z90 = 1.645  # evaluate.py counts a pixel as covered when |error| <= 1.645 * std


# ---------- helpers ----------
def _local_std(image, mask, width=3.0):
    """Std of the measured pixels in a Gaussian window (normalised convolution)."""
    w = (~mask).astype(float)
    x = np.where(mask, 0.0, image)
    s0 = ndimage.gaussian_filter(w, width) + 1e-8
    m1 = ndimage.gaussian_filter(w * x, width) / s0
    m2 = ndimage.gaussian_filter(w * x * x, width) / s0
    return np.sqrt(np.clip(m2 - m1 ** 2, 0, None))


def _fill_by_normconv(values, valid, width=8.0):
    """Spread `values` from `valid` pixels into the rest with normalised Gaussian convolution."""
    w = valid.astype(float)
    num = ndimage.gaussian_filter(np.where(valid, values, 0.0), width)
    den = ndimage.gaussian_filter(w, width)
    out = num / np.maximum(den, 1e-8)
    if (den < 1e-6).any():  # far from any valid pixel: nearest valid value
        idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        out = np.where(den < 1e-6, values[tuple(idx)], out)
    return out


def interp_sigma(image, mask):
    """Raw uncertainty for spatial interpolation: local texture std times sqrt(1 + distance
    to the nearest measured pixel)."""
    dist = ndimage.distance_transform_edt(mask)
    loc = _fill_by_normconv(_local_std(image, mask), ~mask)
    return np.where(mask, (loc + 1e-4) * np.sqrt(1.0 + dist), 0.0)


# ---------- baselines ----------
def fill_columns(image, mask, prev=None):
    """1D linear interpolation along each column (across missing scan lines), then along
    rows for anything left (e.g. a fully missing column)."""
    out = image.astype(float).copy()
    H, W = out.shape
    y = np.arange(H)
    left = np.zeros_like(mask)
    for j in range(W):
        m = mask[:, j]
        if not m.any():
            continue
        if m.all():
            left[:, j] = True
            continue
        out[m, j] = np.interp(y[m], y[~m], out[~m, j])
    if left.any():
        x = np.arange(W)
        for i in range(H):
            m = left[i]
            if m.any() and not m.all():
                out[i, m] = np.interp(x[m], x[~m], out[i, ~m])
    return out, interp_sigma(image, mask)


def fill_biharmonic(image, mask, prev=None):
    """scikit-image biharmonic inpainting (smooth fill that matches values and slopes at the edges)."""
    from skimage.restoration import inpaint_biharmonic
    out = inpaint_biharmonic(np.where(mask, 0.0, image), mask)
    return out, interp_sigma(image, mask)


def fill_previous(image, mask, prev):
    """Previous frame, matched to the current one by a least-squares offset and scale on the
    measured pixels (each master file is min-max scaled on its own). Uncertainty: local RMS of
    the fit residual on measured pixels, spread into the gaps."""
    if prev is None:
        raise ValueError("fill_previous needs the previous frame")
    ok = ~mask
    A = np.stack([prev[ok], np.ones(ok.sum())], 1)
    (a, b), *_ = np.linalg.lstsq(A, image[ok], rcond=None)
    pred = a * prev + b
    out = np.where(mask, pred, image)
    res2 = np.where(ok, (image - pred) ** 2, 0.0)
    rms = np.sqrt(_fill_by_normconv(res2, ok, width=6.0))
    return out, np.where(mask, rms + 1e-4, 0.0)


METHODS = {
    "columns": fill_columns,
    "biharmonic": fill_biharmonic,
    "previous_frame": fill_previous,
}
NEEDS_PREV = {"previous_frame"}


# ---------- calibration ----------
def conformal_scale(abs_errors, raw_sigmas, coverage=0.90):
    """Split-conformal factor c such that |error| <= Z90 * c * raw_sigma holds for `coverage`
    of the calibration pixels. Arrays are pooled missing pixels from held-out frames."""
    r = np.concatenate([np.ravel(e) for e in abs_errors]) / np.maximum(
        np.concatenate([np.ravel(s) for s in raw_sigmas]), 1e-12)
    n = r.size
    q = np.quantile(r, min(1.0, np.ceil((n + 1) * coverage) / n), method="higher")
    return float(q / Z90)


DIST_BINS = (0, 1.5, 2.5, 4.5, 8.5, 16.5, np.inf)  # distance (px) to the nearest measured pixel


class DistanceConformal:
    """Mondrian (group-wise) split conformal: one scale factor per bin of distance to the nearest
    measured pixel, so pixels deep inside large holes get their own calibration."""

    def __init__(self, bins=DIST_BINS, coverage=0.90):
        self.bins, self.coverage, self.c = np.asarray(bins), coverage, None

    def _bin(self, mask):
        return np.digitize(ndimage.distance_transform_edt(mask), self.bins[1:-1])

    def fit(self, abs_errors, raw_sigmas, masks):
        b = np.concatenate([self._bin(m)[m] for m in masks])
        e = np.concatenate([np.ravel(x) for x in abs_errors])
        s = np.concatenate([np.ravel(x) for x in raw_sigmas])
        glob = conformal_scale([e], [s], self.coverage)
        self.c = np.array([conformal_scale([e[b == k]], [s[b == k]], self.coverage) if (b == k).sum() > 200 else glob
                           for k in range(len(self.bins) - 1)])
        return self

    def __call__(self, sigma, mask):
        return sigma * self.c[self._bin(mask)]


_TRI = {}


def fill_scattered(image, mask, prev=None):
    """Linear interpolation on the Delaunay triangulation of the measured pixels (works for any
    sampling pattern, e.g. scattered pixels from a hopping-mode scan); nearest value outside the hull."""
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import Delaunay
    ok = ~mask
    miss = np.argwhere(mask)
    out = image.astype(float).copy()
    if len(miss):
        key = hash(np.packbits(mask).tobytes())  # the spatial and residual fills share one triangulation
        if _TRI.get("key") != key:
            _TRI.update(key=key, tri=Delaunay(np.argwhere(ok)))
        f = LinearNDInterpolator(_TRI["tri"], image[ok])
        v = f(miss)
        bad = np.isnan(v)
        if bad.any():
            idx = ndimage.distance_transform_edt(mask, return_distances=False, return_indices=True)
            v[bad] = image[tuple(idx)][mask][bad]
        out[mask] = v
    return out, interp_sigma(image, mask)


METHODS["scattered"] = fill_scattered
