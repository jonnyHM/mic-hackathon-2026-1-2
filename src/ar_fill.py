"""Audio-style gap filling along scan lines (packet-loss concealment).

Each scan line is a 1D signal. For every run of missing pixels, an autoregressive model is fitted by
Burg's method to the measured samples just before the run (forward) and, time-reversed, just after it
(backward). Both extrapolate into the run and are cross-faded with weights that favour the nearer side.
The AR forecast-error variance grows with the distance into the gap (sigma_e^2 * sum psi_j^2), which
gives a per-pixel std. Only runs inside a line are filled this way; whole missing lines are left to
the 2D methods (no context on that line).
"""
from __future__ import annotations

import numpy as np


def burg(x, order):
    """AR coefficients a (x[n] ~ sum_k a[k] x[n-1-k]) and innovation variance, by Burg's method."""
    x = np.asarray(x, float)
    f, b = x[1:].copy(), x[:-1].copy()
    a = np.zeros(0)
    e = float(np.mean(x ** 2))
    for _ in range(order):
        den = np.dot(f, f) + np.dot(b, b)
        if den <= 1e-20 or len(f) < 2:
            break
        k = 2 * np.dot(f, b) / den
        a = np.concatenate([a - k * a[::-1], [k]])
        f, b = (f - k * b)[1:], (b - k * f)[:-1]
        e *= 1 - k * k
    return a, max(e, 1e-12)


def _forecast(ctx, n, order):
    """Extrapolate n samples after ctx; returns (values, variance)."""
    mu = ctx.mean()
    a, e = burg(ctx - mu, min(order, len(ctx) // 2))
    p = len(a)
    buf = list(ctx[-p:] - mu) if p else []
    out = np.empty(n)
    psi = np.zeros(n)
    psi[0] = 1.0
    for i in range(n):
        out[i] = sum(a[k] * buf[-1 - k] for k in range(p)) if p else 0.0
        buf.append(out[i])
        if i > 0:  # impulse response of the AR filter
            psi[i] = sum(a[k] * psi[i - 1 - k] for k in range(min(p, i)))
    var = e * np.cumsum(psi ** 2)
    return out + mu, var


def _runs(m):
    """(start, stop) of True runs in a 1D bool array."""
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def ar_fill(image, mask, order=8, context=48, min_context=12):
    """Fill gaps along rows. Returns (recon, std, filled) with filled = pixels this method handled."""
    out = image.astype(float).copy()
    std = np.zeros_like(out)
    filled = np.zeros_like(mask)
    H, W = mask.shape
    for i in range(H):
        m = mask[i]
        if not m.any() or m.all():
            continue
        for s, t in _runs(m):
            n = t - s
            left = image[i, max(0, s - context):s][~m[max(0, s - context):s]]
            right = image[i, t:t + context][~m[t:t + context]]
            ests, vars_ = [], []
            if len(left) >= min_context:
                v, var = _forecast(left, n, order)
                ests.append(v); vars_.append(var)
            if len(right) >= min_context:
                v, var = _forecast(right[::-1], n, order)
                ests.append(v[::-1]); vars_.append(var[::-1])
            if not ests:
                continue
            if len(ests) == 2:  # inverse-variance cross-fade of forward and backward forecasts
                w0, w1 = 1 / vars_[0], 1 / vars_[1]
                val = (w0 * ests[0] + w1 * ests[1]) / (w0 + w1)
                var = 1 / (w0 + w1)
            else:
                val, var = ests[0], vars_[0]
            out[i, s:t], std[i, s:t] = val, np.sqrt(var)
            filled[i, s:t] = True
    return out, std, filled


def lsar_fill(image, mask, order=8, context=32, min_context=12):
    """Least-squares AR interpolation (Janssen, Veldhuis & Vries 1986, the standard audio click/gap
    interpolator): fit an AR model by Burg on the measured context on both sides, then choose the
    missing samples that minimise the total prediction-error energy over context + gap. Uses both
    sides jointly instead of cross-fading two extrapolations. Returns (recon, filled); pixels not filled by LSAR hold the linear interpolation along the line."""
    out = image.astype(float).copy()
    filled = np.zeros_like(mask)
    H, W = mask.shape
    xs = np.arange(W)
    for i in range(H):  # start from linear interpolation along the line; other gaps in the context use it
        if mask[i].any() and not mask[i].all():
            out[i, mask[i]] = np.interp(xs[mask[i]], xs[~mask[i]], image[i, ~mask[i]])
    init = out.copy()
    for i in range(H):
        m = mask[i]
        if not m.any() or m.all():
            continue
        for s, t in _runs(m):
            lo, hi = max(0, s - context), min(W, t + context)
            if (~m[lo:s]).sum() < min_context or (~m[t:hi]).sum() < min_context:
                continue
            seg_m = np.zeros(hi - lo, bool)
            seg_m[s - lo:t - lo] = True            # only this run is unknown
            seg = init[i, lo:hi].copy()
            ctx = image[i, lo:hi][~m[lo:hi]]
            mu = ctx.mean()
            a, _ = burg(ctx - mu, min(order, len(ctx) // 3))
            p = len(a)
            n = hi - lo
            # prediction-error filter rows: e[k] = x[k] - sum a_j x[k-1-j], k = p..n-1
            A = np.zeros((n - p, n))
            for r, k in enumerate(range(p, n)):
                A[r, k] = 1.0
                A[r, k - 1 - np.arange(p)] = -a
            unk = np.flatnonzero(seg_m)
            kn = np.flatnonzero(~seg_m)
            rhs = -A[:, kn] @ (seg[kn] - mu)
            x, *_ = np.linalg.lstsq(A[:, unk], rhs, rcond=None)
            out[i, lo + unk] = x + mu
            filled[i, lo + unk] = True
    return out, filled
