"""Analogy-driven variants of single-pass foveated sampling (same sequential loop as run_foveated.py).

    python scripts/run_analogies.py --max-frames 15

pool   : the substrate is a flat pool floor. Pixels that the previous reconstruction puts on the
         substrate (below an Otsu height threshold, away from the cell edge) are filled with a plane
         fitted to the measured substrate pixels of the current frame, if that fit is tighter than the
         interpolation (inverse-variance combination with the plane's residual std).
coffee : uncertainty diffuses with time. Each pixel keeps its age (frames since last measured); the
         sampling density adds w0 * age, so pixels that have gone stale are revisited.
waterfall: things keep flowing the way they were going. The sampling density is computed on the
         frame extrapolated from the last two reconstructions (prev + (prev - prev2)) plus the squared
         recent change, so pixels go where the edge is moving to, not where it was.
Output: results/analogies/analogies.csv
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "starter_kit")); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage  # noqa: E402
from skimage.filters import threshold_otsu  # noqa: E402

from run_baselines import DAMAGES, damage, pick_frames, prev_path  # noqa: E402
from run_foveated import foveated_pixels, grid_pixels  # noqa: E402
from run_scan_planning import load_seq  # noqa: E402
from src.data import index_dataset, load_frame  # noqa: E402
from src.fusion import FusionModel  # noqa: E402
from src.scan_planning import fit_drift_model, predicted_variance  # noqa: E402


def pool_correct(rec, sig, cur, mask, prev, margin=4):
    """Replace substrate pixels by a plane fit when the plane is the tighter estimate."""
    try:
        thr = threshold_otsu(prev)
    except ValueError:
        return rec, sig
    sub = ndimage.binary_erosion(prev < thr, iterations=margin)
    fit = sub & ~mask
    if fit.sum() < 50:
        return rec, sig
    yy, xx = np.nonzero(fit)
    A = np.stack([np.ones(len(yy)), yy, xx], 1)
    coef, *_ = np.linalg.lstsq(A, cur[fit], rcond=None)
    s_plane = float(np.std(cur[fit] - A @ coef)) + 1e-6
    Y, X = np.mgrid[0:cur.shape[0], 0:cur.shape[1]]
    plane = coef[0] + coef[1] * Y + coef[2] * X
    tgt = sub & mask
    wr, wp = 1 / np.maximum(sig, 1e-6) ** 2, 1 / s_plane ** 2
    out, so = rec.copy(), sig.copy()
    out[tgt] = ((wr * rec + wp * plane) / (wr + wp))[tgt]
    so[tgt] = (1 / np.sqrt(wr + wp))[tgt]
    return out, so


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-frames", type=int, default=15)
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.10, 0.25])
    ap.add_argument("--out", default=str(ROOT / "results" / "analogies"))
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = index_dataset()
    tr = df[(df.split == "train") & (df.t >= 1)].sample(80, random_state=0)
    w = fit_drift_model((load_frame(prev_path(df, r)), load_frame(r.path)) for r in tr.itertuples())
    cal = pick_frames(df, "cal", 8, None)
    rng = np.random.default_rng(1)
    items = []
    for r in cal.itertuples():
        c, p = load_frame(r.path), load_frame(prev_path(df, r))
        for b in a.budgets:
            for m in (rng.random(c.shape) > b, ~grid_pixels(c.shape, int(b * c.size), r.t)):
                items.append((np.where(m, 0, c), m, p, c))
    model = FusionModel("scattered", resid="scattered").fit(items)
    rows = []
    for s in sorted(df.loc[df.split == "test", "seq"].unique()):
        frames = load_seq(df, s, a.max_frames)
        for b in a.budgets:
            for variant in ("foveated", "pool", "coffee", "waterfall", "pool+coffee+waterfall"):
                g = np.random.default_rng(0)
                prev, psig = frames[0], np.zeros_like(frames[0])
                prev2 = frames[0]
                age = np.zeros_like(frames[0])
                for t in range(1, len(frames)):
                    cur = frames[t]
                    if "waterfall" in variant:
                        d = prev - prev2
                        var = predicted_variance(np.clip(prev + d, 0, 1), psig, w) + ndimage.gaussian_filter(d ** 2, 2.0)
                    else:
                        var = predicted_variance(prev, psig, w)
                    if "coffee" in variant:
                        var = var + w[0] * age
                    keep = foveated_pixels(var, int(round(b * cur.size)), g, t)
                    mask = ~keep
                    rec, sig = model.predict(np.where(mask, 0, cur), mask, prev)
                    if "pool" in variant:
                        rec, sig = pool_correct(rec, sig, cur, mask, prev)
                    age = np.where(mask, age + 1, 0)
                    rows.append({"seq": s, "t": t, "budget": b, "variant": variant,
                                 "full_PSNR": float(10 * np.log10(1 / np.mean((rec - cur) ** 2))),
                                 "full_RMSE": float(np.sqrt(np.mean((rec - cur) ** 2))),
                                 "coverage_90": float(np.mean(np.abs(rec - cur)[mask] <= 1.645 * sig[mask]))})
                    prev2, prev, psig = prev, rec, sig
        print("done", s, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "analogies.csv", index=False)
    tab = res.groupby(["budget", "variant"])[["full_PSNR", "full_RMSE", "coverage_90"]].mean().round(4)
    print(tab.to_string())


if __name__ == "__main__":
    main()
