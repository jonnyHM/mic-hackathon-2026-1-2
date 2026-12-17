"""Scanner-distortion stress test for the sparse-raster pixel scan (Ayar protocol, travel time as before).

    python scripts/replicate_ayar_distortion.py --set test2020 --configs clean k0.03 k0.1
    python scripts/replicate_ayar_distortion.py --set test2020 --configs s0.5 s1

The challenge author warned that arbitrary scan order can distort the image through scanner
non-linearity (personal communication, Dec 2026). The path is already sparse-raster (src/scan_time.py);
here the measured pixel values are DISTORTED: the instrument records pixel p, but the tip was at p + e.
  kK : overshoot after a jump. The pixel reached by a jump of length d (> 1 px) is measured at
       p + K * (d - 1) * (unit jump direction). K is px of error per px jumped (ESTIMATED; not given).
  sS : pass offset. Every pass after the first is shifted as a whole by a random vector with std S px
       per axis (slow-axis hysteresis / creep between passes; ESTIMATED).
  clean: no distortion (reference).
Values at p + e come from bilinear interpolation of the recorded frame. Distortion enters only the
measured values used for the final reconstruction of each frame (and hence the next frame's prior); the
within-frame stage planning sees undistorted values (slightly optimistic for our method).
Line methods are left undistorted (conservative: it favours them).
Output: results/replicate_ayar_distortion/<set>_<configs>.csv
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "starter_kit")); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from replicate_ayar import metrics, setup  # noqa: E402
from run_foveated import staged  # noqa: E402
from run_scan_planning import load_seq  # noqa: E402
from src.scan_time import path_cost, sparse_raster_order  # noqa: E402

VARIANTS = {"ours": dict(stages=(0.4, 0.2, 0.2, 0.2), run=1),
            "ours_2st_runs8": dict(stages=(0.6, 0.4), run=8)}


def parse(cfg):
    if cfg == "clean":
        return 0.0, 0.0
    if cfg.startswith("k"):
        return float(cfg[1:]), 0.0
    if cfg.startswith("s"):
        return 0.0, float(cfg[1:])
    raise ValueError(cfg)


def distorted_values(cur, parts, k, s, rng):
    """Image whose measured pixels hold values sampled at the distorted tip positions."""
    out = cur.copy()
    pts, offs = [], []
    for i, m in enumerate(parts):
        p = sparse_raster_order(m)
        if not len(p):
            continue
        o = rng.normal(0, s, 2) if (i > 0 and s > 0) else np.zeros(2)
        pts.append(p); offs.append(np.repeat(o[None], len(p), 0))
    p = np.concatenate(pts).astype(float)
    e = np.concatenate(offs)
    if k > 0:
        v = np.diff(p, axis=0, prepend=p[:1])
        d = np.hypot(v[:, 0], v[:, 1])
        u = np.divide(v, d[:, None], out=np.zeros_like(v), where=d[:, None] > 0)
        e = e + k * np.maximum(d - 1, 0)[:, None] * u
    q = p + e
    vals = ndi.map_coordinates(cur, [q[:, 0], q[:, 1]], order=1, mode="nearest")
    out[p[:, 0].astype(int), p[:, 1].astype(int)] = vals
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["test2020", "heldout2022"], default="test2020")
    ap.add_argument("--configs", nargs="+", default=["clean", "k0.03", "k0.1"])
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--masking", type=float, nargs="+", default=[0.6, 0.7, 0.8, 0.85, 0.9])
    ap.add_argument("--out", default=str(ROOT / "results" / "replicate_ayar_distortion"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fn = out / f"{a.set}_{'_'.join(a.configs)}.csv"
    df, test, w, m_rows, m_pix, policy, net = setup(a.set)
    rows = []
    for s in test:
        frames = load_seq(df, s, a.max_frames)
        H, W = frames[0].shape
        for f in a.masking:
            n_pix = int(round((1 - f) * H * W))
            keys = [(c, v) for c in a.configs for v in VARIANTS]
            state = {kv: (frames[0], frames[0], np.zeros((H, W))) for kv in keys}
            rngs = {kv: np.random.default_rng(0) for kv in keys}
            drng = {kv: np.random.default_rng(1) for kv in keys}
            for t in range(1, len(frames)):
                cur = frames[t]
                for (c, v) in keys:
                    k, sd = parse(c)
                    prev2, prev, psig = state[(c, v)]
                    cfg = VARIANTS[v]
                    mo, parts = staged(cur, n_pix, prev, psig, w, rngs[(c, v)], t, m_pix, cfg["stages"], prev2=prev2,
                                       policy=policy, run=cfg["run"], return_stages=True)
                    meas = distorted_values(cur, parts, k, sd, drng[(c, v)]) if (k or sd) else cur
                    rec, sig = m_pix.predict(np.where(mo, 0, meas), mo, prev)
                    state[(c, v)] = (prev, rec, sig)
                    hops, extra = path_cost(parts)
                    rows.append({"seq": s, "t": t, "masking": f, "config": c, "method": v, "hops": hops,
                                 "extra": extra, "H": H, "W": W, **metrics(cur, rec)})
            print(f"{s} masking {f:.2f} done", flush=True)
            pd.DataFrame(rows).to_csv(fn, index=False)
    d = pd.DataFrame(rows)
    print(d.groupby(["config", "method", "masking"]).PSNR.mean().unstack([0, 1]).round(2).to_string())


if __name__ == "__main__":
    main()
