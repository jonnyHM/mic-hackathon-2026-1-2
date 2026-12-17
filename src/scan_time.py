"""Scan-time model for hopping-mode SICM with a scan-path constraint.

Assumptions (from the challenge author, personal communication, Dec 2026):
  - hop rate 66 hops/s on average (range 50-120 Hz), plus a 2 ms delay per hop -> t_hop = 1/66 s + 2 ms
  - 5-20 min per frame; 8 min is a reasonable reference frame time
  - arbitrary pixel order is technically possible, but scanner non-linearity can distort the image.

Path constraint: the pixels measured in one stage are visited in SPARSE-RASTER order (serpentine over the
rows that hold at least one pixel, left-to-right then right-to-left). The fast axis therefore moves
monotonically along each row exactly as in a normal raster scan, only skipping hops; there are no
arbitrary long diagonal jumps. Each stage is one such pass; between stages the tip returns to the first
pixel of the next pass.

Cost of a frame, in units of one hop period:
    T = n_hops + tau * extra
where extra = sum over consecutive pixels of max(d - 1, 0) and d is the Euclidean distance in pixels
(a move to a neighbour happens during the hop and costs nothing extra, as in a normal raster).
tau = time to move the retracted pipette laterally by one pixel / t_hop. tau is NOT given by the author
and is an ESTIMATED parameter; results are reported for a range of tau.
A full raster frame costs H * W.
"""
import numpy as np

HOP_RATE_HZ = 66.0
RETRACT_DELAY_S = 0.002
T_HOP_S = 1.0 / HOP_RATE_HZ + RETRACT_DELAY_S
REF_FRAME_MIN = 8.0


def sparse_raster_order(measured):
    """(N, 2) array of (row, col) of the measured pixels in serpentine row order."""
    pts = []
    flip = False
    for r in np.flatnonzero(measured.any(1)):
        cols = np.flatnonzero(measured[r])
        if flip:
            cols = cols[::-1]
        pts.append(np.column_stack([np.full(cols.size, r), cols]))
        flip = not flip
    return np.concatenate(pts) if pts else np.zeros((0, 2), int)


def path_cost(stage_masks):
    """stage_masks: list of boolean arrays, True = measured in that stage (disjoint).
    Returns (n_hops, extra) where extra is the summed jump length beyond neighbour moves, in pixels."""
    pts = [sparse_raster_order(m) for m in stage_masks if m.any()]
    if not pts:
        return 0, 0.0
    p = np.concatenate(pts).astype(float)
    d = np.hypot(*np.diff(p, axis=0).T)
    return int(len(p)), float(np.maximum(d - 1.0, 0.0).sum())


def time_fraction(n_hops, extra, shape, tau):
    """Frame time relative to a full raster scan of the same frame."""
    H, W = shape
    return (n_hops + tau * extra) / (H * W)
