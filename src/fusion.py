"""Temporal + spatial fusion for challenge 1.2 (our method).

For frame t with measured pixels (mask == False) and the previous frame (prev):
1. spatial fill   s, sigma_s : in-frame inpainting of the current frame (biharmonic or column interpolation)
2. temporal prior p          : previous frame, offset/scale-matched and shifted by the rigid drift found
                               by masked cross-correlation on the measured pixels (motion="global");
                               motion="flow" warps by dense optical flow against the spatial fill instead
3. change fill    q, sigma_q : q = p + interpolate(measured - p). The measured lines tell us how the
                               sample changed since the last frame; that change is interpolated into
                               the gaps instead of the image itself.
4. fusion                    : inverse-variance average of s and q. Each sigma is first put on a common
                               scale by its own conformal factor; the fused sigma is then calibrated per
                               distance-to-measured-pixel bin (Mondrian conformal).
Measured pixels are always returned unchanged.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.registration import optical_flow_ilk, phase_cross_correlation
from skimage.transform import warp

from .inpaint import DistanceConformal, fill_biharmonic, fill_columns, fill_scattered, interp_sigma

_FILLERS = {"biharmonic": fill_biharmonic, "columns": fill_columns, "scattered": fill_scattered}


def affine_match(src, dst, valid):
    """a*src + b fitted to dst on `valid` pixels (each master file is min-max scaled on its own)."""
    A = np.stack([src[valid], np.ones(valid.sum())], 1)
    (a, b), *_ = np.linalg.lstsq(A, dst[valid], rcond=None)
    return a * src + b


def warp_prev(prev, target, radius=7):
    """Warp `prev` onto `target` with dense Lucas-Kanade optical flow. Returns (warped, flow magnitude)."""
    v, u = optical_flow_ilk(target, prev, radius=radius)
    H, W = prev.shape
    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    warped = warp(prev, np.array([rr + v, cc + u]), mode="edge", preserve_range=True)
    return warped, np.hypot(u, v)


def global_shift(prev, image, mask):
    """Rigid drift between frames from the measured pixels only (masked normalised cross-correlation,
    Padfield 2012, as implemented in skimage). Returns the (dy, dx) to apply to prev."""
    shift = phase_cross_correlation(image, prev, reference_mask=~mask, moving_mask=np.ones_like(mask))
    shift = shift[0] if isinstance(shift, tuple) else shift
    return np.asarray(shift, float)


def block_match(prev, image, mask, block=24, radius=6, min_valid=40):
    """Puzzle-style local motion: for each block of the current frame, find the integer shift of the
    previous frame that best matches the MEASURED pixels in that block (after offset/scale matching),
    then assemble the shifted pieces with smooth (Gaussian-weighted) blending between blocks."""
    H, W = prev.shape
    ok = ~mask
    num = np.zeros((H, W)); den = np.zeros((H, W))
    pad = np.pad(prev, radius, mode="edge")
    yy, xx = np.mgrid[0:H, 0:W]
    for y0 in range(0, H, block // 2):
        for x0 in range(0, W, block // 2):
            ys, xs = slice(y0, min(H, y0 + block)), slice(x0, min(W, x0 + block))
            v = ok[ys, xs]
            if v.sum() < min_valid:
                continue
            tgt = image[ys, xs][v]
            best, bdy, bdx = np.inf, 0, 0
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    cand = pad[ys.start + radius - dy: ys.stop + radius - dy, xs.start + radius - dx: xs.stop + radius - dx][v]
                    e = np.mean((cand - tgt) ** 2) + 1e-7 * (dy * dy + dx * dx)  # prefer small shifts on ties
                    if e < best:
                        best, bdy, bdx = e, dy, dx
            piece = pad[radius - bdy: radius - bdy + H, radius - bdx: radius - bdx + W]
            cy, cx = y0 + block / 2, x0 + block / 2
            wgt = np.exp(-(((yy - cy) / (block / 2)) ** 2 + ((xx - cx) / (block / 2)) ** 2))
            num += wgt * piece; den += wgt
    return np.where(den > 1e-6, num / np.maximum(den, 1e-12), prev)


def temporal_fill(image, mask, prev, spatial=None, motion=None, resid_fill=fill_columns):
    """Steps 2-3. Returns (q, raw_sigma_q, p) with p the motion-compensated prior."""
    ok = ~mask
    p = affine_match(prev, image, ok)
    if motion == "global":
        sh = global_shift(p, image, mask)
        shifted = affine_match(ndimage.shift(prev, np.round(sh), order=0, mode="nearest"), image, ok)
        if np.mean((shifted - image)[ok] ** 2) < np.mean((p - image)[ok] ** 2):  # keep only if it helps
            p = shifted
    elif motion == "blocks":
        p = affine_match(block_match(p, image, mask), image, ok)
    elif motion == "flow":
        ref = spatial if spatial is not None else fill_columns(image, mask)[0]
        p, _ = warp_prev(p, ref)
        p = affine_match(p, image, ok)
    resid = np.where(ok, image - p, 0.0)
    dq, _ = resid_fill(resid, mask)            # interpolate the change between frames into the gaps
    q = np.where(mask, p + dq, image)
    # uncertainty: local size of the change on measured pixels, growing with distance to them
    sig = interp_sigma(resid, mask)
    return q, sig, p


def fuse(s, sig_s, q, sig_q, mask):
    """Inverse-variance combination of two estimates with (already comparable) std maps."""
    ws, wq = 1.0 / np.maximum(sig_s, 1e-6) ** 2, 1.0 / np.maximum(sig_q, 1e-6) ** 2
    mu = (ws * s + wq * q) / (ws + wq)
    sig = 1.0 / np.sqrt(ws + wq)
    return np.where(mask, mu, s), np.where(mask, sig, 0.0)


class FusionModel:
    """Spatial + motion-compensated temporal fusion with conformal calibration.

    fit(cal_items) with items (image, mask, prev, clean) sets the scale factors; predict(image, mask, prev)
    returns (recon, calibrated sigma).
    """

    def __init__(self, spatial="biharmonic", motion=None, resid="columns"):
        if callable(spatial):  # any f(image, mask) -> (recon, raw_sigma), e.g. a trained U-Net
            self.spatial_fn = spatial
        else:
            self.spatial_fn = _FILLERS[spatial]
        self.resid_fn = _FILLERS[resid]
        self.motion = motion
        self.c_s = self.c_q = 1.0
        self.cal = None

    def _parts(self, image, mask, prev):
        s, sig_s = self.spatial_fn(image, mask)
        q, sig_q, _ = temporal_fill(image, mask, prev, spatial=s, motion=self.motion, resid_fill=self.resid_fn)
        return s, sig_s, q, sig_q

    def fit(self, items):
        from .inpaint import conformal_scale
        parts = [(self._parts(np.where(m, 0, c), m, p), m, c) for _, m, p, c in items]
        self.c_s = conformal_scale([np.abs(s - c)[m] for (s, _, _, _), m, c in parts],
                                   [ss[m] for (_, ss, _, _), m, _ in parts])
        self.c_q = conformal_scale([np.abs(q - c)[m] for (_, _, q, _), m, c in parts],
                                   [sq[m] for (_, _, _, sq), m, _ in parts])
        fused = [(fuse(s, self.c_s * ss, q, self.c_q * sq, m), m, c) for (s, ss, q, sq), m, c in parts]
        self.cal = DistanceConformal().fit([np.abs(f - c)[m] for (f, _), m, c in fused],
                                           [sf[m] for (_, sf), m, _ in fused], [m for _, m, _ in fused])
        return self

    def predict(self, image, mask, prev):
        s, ss, q, sq = self._parts(image, mask, prev)
        f, sf = fuse(s, self.c_s * ss, q, self.c_q * sq, mask)
        return f, self.cal(sf, mask)
