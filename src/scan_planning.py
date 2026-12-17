"""Choose which scan lines to measure in the next frame (challenge 1.2, scan prediction).

Drift-variance model: how much each pixel is expected to change before the next frame,
    v(x) = w0 + w1 * |grad f_t(x)|^2 + w2 * sigma_t(x)^2
fitted by least squares on consecutive clean frames of the TRAINING sequences (edges of cells move,
flat substrate does not). sigma_t is the current reconstruction's std (0 on training pairs, so w2 is
set to 1: unmeasured pixels add their own reconstruction variance).

Row selection: greedy. Pick the row with the largest summed variance, then damp the variance of
nearby rows (a measured row also informs its neighbours through interpolation), repeat.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .fusion import affine_match


def _features(frame):
    gy, gx = np.gradient(ndimage.gaussian_filter(frame, 1.0))
    return ndimage.gaussian_filter(gx ** 2 + gy ** 2, 2.0)


def fit_drift_model(pairs):
    """pairs: iterable of (f_t, f_t+1) clean frames. Returns weights (w0, w1)."""
    X, y = [], []
    for a, b in pairs:
        r2 = ndimage.gaussian_filter((b - affine_match(a, b, np.ones_like(a, bool))) ** 2, 2.0)
        X.append(np.stack([np.ones(a.size), _features(a).ravel()], 1))
        y.append(r2.ravel())
    X, y = np.concatenate(X), np.concatenate(y)
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    return np.clip(w, 1e-12, None)


def predicted_variance(frame, sigma, w):
    return w[0] + w[1] * _features(frame) + np.asarray(sigma) ** 2


def select_rows_guided(var, n_rows, length=2.0):
    """Greedy row selection on a predicted-variance map. Returns a bool vector, True = measure."""
    score = var.sum(1).astype(float)
    H = len(score)
    y = np.arange(H)
    chosen = np.zeros(H, bool)
    for _ in range(n_rows):
        s = np.where(chosen, -np.inf, score)
        r = int(np.argmax(s))
        chosen[r] = True
        score *= 1.0 - np.exp(-0.5 * ((y - r) / length) ** 2)
    return chosen


def select_rows_regular(H, n_rows, t):
    """Evenly spaced rows, offset shifted every frame so all rows get revisited."""
    step = H / n_rows
    rows = (np.floor(np.arange(n_rows) * step) + (t * 1.618 * step) % step).astype(int) % H
    m = np.zeros(H, bool)
    m[rows] = True
    return m


def select_rows_random(H, n_rows, rng):
    m = np.zeros(H, bool)
    m[rng.choice(H, n_rows, replace=False)] = True
    return m


def rows_to_mask(measured_rows, W):
    """(H,) bool measured -> (H, W) mask, True = missing (evaluate.py convention)."""
    return np.repeat(~measured_rows[:, None], W, axis=1)


def run_sequence(frames, model, strategy, fraction, w=None, seed=0):
    """Simulate sparse scanning of a sequence. Frame 0 is fully measured; frame t >= 1 measures
    round(fraction * H) rows chosen by `strategy` ('regular' | 'random' | 'guided' | 'hybrid') and is
    reconstructed by `model.predict(image, mask, prev)` with prev = the previous RECONSTRUCTION.
    Yields (t, mask, recon, sigma)."""
    rng = np.random.default_rng(seed)
    prev, prev_sig = frames[0], np.zeros_like(frames[0])
    H, W = prev.shape
    n = max(1, int(round(fraction * H)))
    for t in range(1, len(frames)):
        if strategy == "regular":
            rows = select_rows_regular(H, n, t)
        elif strategy == "random":
            rows = select_rows_random(H, n, rng)
        elif strategy == "guided":
            rows = select_rows_guided(predicted_variance(prev, prev_sig, w), n)
        elif strategy == "hybrid":  # half evenly spaced (never leave big gaps), half where change is expected
            rows = select_rows_regular(H, n // 2, t)
            var = predicted_variance(prev, prev_sig, w)
            var[rows] = 0
            rows |= select_rows_guided(var, n - rows.sum())
        else:
            raise ValueError(strategy)
        mask = rows_to_mask(rows, W)
        cur = frames[t]
        rec, sig = model.predict(np.where(mask, 0, cur), mask, prev)
        yield t, mask, rec, sig
        prev, prev_sig = rec, sig
