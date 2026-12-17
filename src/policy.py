"""Learned sampling policy (after SLADS, Godaliyadda et al. 2017, arXiv:1703.04653).

Instead of "measure where the error bar is largest", a regressor predicts for every unmeasured pixel
the error that measuring it would remove: the true |error| of the current reconstruction, smoothed
with a Gaussian of width c (measuring a pixel also fixes its neighbourhood through interpolation).
Features are all computable on the instrument without the truth:
  calibrated std, distance to the nearest measured pixel, gradient of the reconstruction,
  change since the previous frame, drift-variance prediction, local std of measured values.
Trained only on TRAINING sequences.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .inpaint import _local_std
from .scan_planning import predicted_variance

C = 2.0
EPS = 1e-6


def features(rec, sig, mask, prev, w):
    dist = ndimage.distance_transform_edt(mask)
    grad = ndimage.gaussian_gradient_magnitude(rec, 1.0)
    change = ndimage.gaussian_filter(np.abs(rec - prev), 1.0)
    drift = predicted_variance(prev, np.zeros_like(prev), w)
    loc = _local_std(rec, mask, 3.0)
    F = [np.log(sig + EPS), np.log1p(dist), np.log(grad + EPS), np.log(change + EPS), np.log(drift + EPS), np.log(loc + EPS)]
    return np.stack([f.ravel() for f in F], 1)


def target(rec, cur):
    return np.log(ndimage.gaussian_filter(np.abs(rec - cur), C) + EPS).ravel()


class LearnedPolicy:
    def __init__(self, w):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.w = w
        self.reg = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, random_state=0)

    def fit(self, examples, n_per=4000, seed=0):
        """examples: iterable of (rec, sig, mask, prev, cur)."""
        rng = np.random.default_rng(seed)
        X, y = [], []
        for rec, sig, mask, prev, cur in examples:
            idx = np.flatnonzero(mask.ravel())
            idx = rng.choice(idx, size=min(n_per, idx.size), replace=False)
            X.append(features(rec, sig, mask, prev, self.w)[idx]); y.append(target(rec, cur)[idx])
        self.reg.fit(np.concatenate(X), np.concatenate(y))
        return self

    def score(self, rec, sig, mask, prev):
        """Predicted removable error per pixel (0 on measured pixels)."""
        s = np.exp(self.reg.predict(features(rec, sig, mask, prev, self.w))).reshape(mask.shape)
        return np.where(mask, s, 0.0)
