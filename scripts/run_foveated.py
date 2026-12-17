"""Foveated (saccade-like) pixel sampling vs whole scan lines, at equal pixel budget.

    python scripts/run_foveated.py                 # 20 frames per test sequence, budgets 10 % and 25 %

Motivation: in hopping-mode SICM every pixel is a separate approach and "the order of imaging pixels
is not pre-determined" (Novak et al., Nat. Methods 6, 279, 2009), so a scan need not consist of whole
lines. Like the retina (dense fovea, sparse periphery) and saccades (look where information is), the
foveated pattern spends a sparse regular grid over the whole frame and puts the remaining pixels
where the drift-variance model predicts change.

Same sequential loop as run_scan_planning.py: frame 0 fully measured, later frames reconstructed with
the previous reconstruction as prior. Rows are reconstructed with FusionModel("columns"), scattered
pixels with FusionModel("scattered") (Delaunay linear interpolation). Output: results/foveated/foveated.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "starter_kit")); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from evaluate import compute_metrics  # noqa: E402
from run_baselines import DAMAGES, damage, pick_frames, prev_path  # noqa: E402
from run_scan_planning import load_seq  # noqa: E402
from src.data import IMAGE_DIR, index_dataset, load_frame  # noqa: E402
from src.fusion import FusionModel  # noqa: E402
from src.scan_planning import (fit_drift_model, predicted_variance, rows_to_mask,  # noqa: E402
                               select_rows_guided, select_rows_regular)


def grid_pixels(shape, n, t=0):
    """About n pixels on a regular lattice, offset each frame."""
    H, W = shape
    s = np.sqrt(H * W / n)
    ys = np.arange((t * 0.618 * s) % s, H, s).astype(int)
    xs = np.arange((t * 0.382 * s) % s, W, s).astype(int)
    m = np.zeros(shape, bool)
    m[np.ix_(ys, xs)] = True
    return m


def foveated_pixels(var, n, rng, t=0, grid_share=0.3):
    """grid_share of the budget on a sparse lattice, the rest drawn with probability ~ predicted variance."""
    m = grid_pixels(var.shape, int(grid_share * n), t)
    k = n - int(m.sum())
    p = np.where(m, 0, var).ravel()
    p = p / p.sum()
    idx = rng.choice(p.size, size=k, replace=False, p=p)
    m.ravel()[idx] = True
    return m


def _trajectory_mask(shape, n, curve):
    """First n distinct pixels visited by a continuous trajectory curve(k, tt) -> (y, x), with the
    trajectory density parameter k increased until it visits at least n pixels."""
    H, W = shape
    for k in range(1, 400):
        tt = np.linspace(0, 1, 40 * (H + W) * k)
        y, x = curve(k, tt)
        y = np.clip(np.round(y), 0, H - 1).astype(int); x = np.clip(np.round(x), 0, W - 1).astype(int)
        lin = y * W + x
        _, first = np.unique(lin, return_index=True)
        if len(first) >= n:
            keep = lin[np.sort(first)][:n]
            m = np.ones(H * W, bool); m[keep] = False
            return m.reshape(H, W)
    raise RuntimeError("budget too large for trajectory")


def spiral_mask(shape, n, t=0):
    """Archimedean spiral from the centre (constant arm spacing), rotated each frame."""
    H, W = shape
    R = np.hypot(H, W) / 2
    def curve(k, tt):
        th = 2 * np.pi * k * tt
        r = R * tt
        return H / 2 + r * np.sin(th + t), W / 2 + r * np.cos(th + t)
    return _trajectory_mask(shape, n, curve)


def lissajous_mask(shape, n, t=0):
    """Lissajous trajectory x = sin(k*s), y = sin((k+1)*s + phase), as in fast SPM scanning."""
    H, W = shape
    def curve(k, tt):
        sgrid = 2 * np.pi * tt
        return (H - 1) / 2 * (1 + np.sin((k + 1) * sgrid + 0.5 + 0.3 * t)), (W - 1) / 2 * (1 + np.sin(k * sgrid))
    return _trajectory_mask(shape, n, curve)


def contour_mask(prev, n, t=0, grid_share=0.3):
    """Contour following: a sparse grid plus the pixels with the largest gradient of the previous
    reconstruction (the predicted cell edges), deterministic."""
    from scipy import ndimage as ndi
    keep = grid_pixels(prev.shape, int(grid_share * n), t)
    g = ndi.gaussian_gradient_magnitude(prev, 1.5)
    g[keep] = -1
    idx = np.argsort(g.ravel())[::-1][: n - int(keep.sum())]
    keep.ravel()[idx] = True
    return ~keep


def staged_rows(cur, n_pix, prev, model, t, stages=(0.5, 0.25, 0.25)):
    """House-style for raster-only instruments: first evenly spaced rows, then rows where the current
    reconstruction's std (summed along the row) is largest, with greedy neighbour damping."""
    H, W = cur.shape
    n_rows = max(1, round(n_pix / W))
    rows = select_rows_regular(H, max(1, int(round(stages[0] * n_rows))), t)
    done = stages[0]
    for frac in stages[1:]:
        done += frac
        m = rows_to_mask(rows, W)
        _, sig = model.predict(np.where(m, 0, cur), m, prev)
        var = sig ** 2
        var[rows] = 0
        k = int(round(done * n_rows)) - int(rows.sum())
        if k > 0:
            rows = rows | select_rows_guided(var, k)
    return rows_to_mask(rows, W)


def _add_runs(m, p, k, run, rng):
    """Measure k more pixels (m: True = missing) drawn ~ p, as horizontal runs of `run` pixels."""
    H, W = m.shape
    m = m.copy()
    if run <= 1:
        idx = rng.choice(p.size, size=k, replace=False, p=p / p.sum())
        m.ravel()[idx] = False
        return m
    added = 0
    while added < k:
        n_c = max(1, int(np.ceil((k - added) / run)))
        n_c = min(n_c, int((p > 0).sum()))
        if n_c == 0:
            break
        idx = rng.choice(p.size, size=n_c, replace=False, p=p / p.sum())
        for i in idx:
            r, c = divmod(int(i), W)
            c0 = min(max(c - run // 2, 0), W - run)
            seg = m[r, c0:c0 + run]
            new = np.flatnonzero(seg)[: k - added]
            seg[new] = False
            added += new.size
            p.reshape(H, W)[r, c0:c0 + run] = 0
            if added >= k:
                break
    return m


def staged(cur, n_pix, prev, prev_sig, w, rng, t, model, stages=(0.6, 0.4), prev2=None, policy=None,
           run=1, return_stages=False):
    """House-style: lay the foundation first (foveated pattern with stages[0] of the budget), reconstruct,
    then spend each further stage where the CURRENT calibrated std is largest (weighted draw ~ sigma^2)."""
    if prev2 is not None:  # waterfall: first stage follows the extrapolated motion
        from scipy import ndimage as ndi
        d = prev - prev2
        var = predicted_variance(np.clip(prev + d, 0, 1), prev_sig, w) + ndi.gaussian_filter(d ** 2, 2.0)
        m = ~foveated_pixels(var, int(stages[0] * n_pix), rng, t)
    else:
        m = sample("pixels_foveated", cur.shape, int(stages[0] * n_pix), prev, prev_sig, w, rng, t)
    done = stages[0]
    parts = [~m]
    for frac in stages[1:]:
        done += frac
        rec, sig = model.predict(np.where(m, 0, cur), m, prev)
        score = policy.score(rec, sig, m, prev) if policy is not None else sig
        p = np.where(m, score ** 2, 0).ravel()
        k = int(round(done * n_pix)) - int((~m).sum())
        m_new = _add_runs(m, p, k, run, rng)
        parts.append(m & ~m_new)
        m = m_new
    return (m, parts) if return_stages else m


def sample(strategy, shape, n_pix, prev, prev_sig, w, rng, t):
    H, W = shape
    if strategy == "rows_regular":
        return rows_to_mask(select_rows_regular(H, max(1, round(n_pix / W)), t), W)
    if strategy == "rows_guided":
        return rows_to_mask(select_rows_guided(predicted_variance(prev, prev_sig, w), max(1, round(n_pix / W))), W)
    if strategy == "pixels_random":
        m = np.zeros(H * W, bool); m[rng.choice(H * W, n_pix, replace=False)] = True
        return ~m.reshape(H, W)
    if strategy == "pixels_grid":
        return ~grid_pixels(shape, n_pix, t)
    if strategy == "pixels_spiral":
        return spiral_mask(shape, n_pix, t)
    if strategy == "pixels_lissajous":
        return lissajous_mask(shape, n_pix, t)
    if strategy == "pixels_contour":
        return contour_mask(prev, n_pix, t)
    if strategy.startswith("pixels_foveated"):
        return ~foveated_pixels(predicted_variance(prev, prev_sig, w), n_pix, rng, t)
    raise ValueError(strategy)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default=str(IMAGE_DIR))
    ap.add_argument("--out", default=str(ROOT / "results" / "foveated"))
    ap.add_argument("--max-frames", type=int, default=20)
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.10, 0.25])
    ap.add_argument("--strategies", nargs="+",
                    default=["rows_regular", "rows_guided", "pixels_random", "pixels_grid", "pixels_foveated",
                             "pixels_two_stage", "pixels_four_stage"])
    ap.add_argument("--test-seqs", nargs="+", default=None,
                    help="override the test split, e.g. sicm2022_s0 sicm2022_s8. All sequences of the same family "
                         "are then removed from training (generalisation to an unseen recording session)")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = index_dataset(a.images)
    if a.test_seqs:
        fams = {x.rsplit("_s", 1)[0] for x in a.test_seqs}
        df.loc[df.split == "test", "split"] = "train"
        df.loc[df.family.isin(fams), "split"] = "unused"
        df.loc[df.seq.isin(a.test_seqs), "split"] = "test"
        print("test:", a.test_seqs, "| families removed from training:", sorted(fams), flush=True)
    tr = df[(df.split == "train") & (df.t >= 1)].sample(80, random_state=0)
    w = fit_drift_model((load_frame(prev_path(df, r)), load_frame(r.path)) for r in tr.itertuples())

    # calibration items: row damages and scattered-pixel masks on the cal frames (clean previous frame)
    cal = pick_frames(df, "cal", 8, None)
    rng = np.random.default_rng(1)
    rows_items, pix_items = [], []
    for r in cal.itertuples():
        c, p = load_frame(r.path), load_frame(prev_path(df, r))
        for label in DAMAGES:
            m, _ = damage(c, label, f"cal_{r.seq}_t{r.t:03d}")
            rows_items.append((np.where(m, 0, c), m, p, c))
        for b in a.budgets:
            for m in (rng.random(c.shape) > b, ~grid_pixels(c.shape, int(b * c.size), r.t)):
                pix_items.append((np.where(m, 0, c), m, p, c))
    models = {"rows": FusionModel("columns").fit(rows_items),
              "pixels": FusionModel("scattered", resid="scattered").fit(pix_items)}
    policy = None
    if any("_learned" in s for s in a.strategies):
        # learned sampling policy, trained on TRAINING sequences (clean previous frame as prior)
        from src.policy import LearnedPolicy
        tr2 = df[(df.split == "train") & (df.t >= 1)].sample(60, random_state=1)
        ex, g = [], np.random.default_rng(2)
        for r in tr2.itertuples():
            c, p = load_frame(r.path), load_frame(prev_path(df, r))
            for b in a.budgets:
                frac = float(g.choice([0.3, 0.4, 0.6]))
                m = ~foveated_pixels(predicted_variance(p, np.zeros_like(p), w), int(frac * b * c.size), g)
                rec, sig = models["pixels"].predict(np.where(m, 0, c), m, p)
                ex.append((rec, sig, m, p, c))
        policy = LearnedPolicy(w).fit(ex)
        print("learned policy trained on", len(ex), "examples", flush=True)
    if any(s.endswith("_blocks") for s in a.strategies):
        models["pixels_blocks"] = FusionModel("scattered", resid="scattered", motion="blocks").fit(pix_items)

    rows = []
    for s in sorted(df.loc[df.split == "test", "seq"].unique()):
        frames = load_seq(df, s, a.max_frames)
        for b in a.budgets:
            for strat in a.strategies:
                model = models["rows" if strat.startswith("rows") else ("pixels_blocks" if strat.endswith("_blocks") else "pixels")]
                rng = np.random.default_rng(0)
                prev, prev_sig = frames[0], np.zeros_like(frames[0])
                prev2 = frames[0]
                for t in range(1, len(frames)):
                    cur = frames[t]
                    n_pix = int(round(b * cur.size))
                    if strat.startswith("pixels_stages_"):
                        spec = strat[len("pixels_stages_"):].split("_")[0]
                        st = tuple(float(x) for x in spec.split("-"))
                        mask = staged(cur, n_pix, prev, prev_sig, w, rng, t, model, st,
                                      prev2=prev2 if "_wf" in strat else None,
                                      policy=policy if "_learned" in strat else None)
                    elif strat == "rows_staged":
                        mask = staged_rows(cur, n_pix, prev, model, t)
                    elif strat == "pixels_two_stage":
                        mask = staged(cur, n_pix, prev, prev_sig, w, rng, t, model, (0.6, 0.4))
                    elif strat == "pixels_four_stage":
                        mask = staged(cur, n_pix, prev, prev_sig, w, rng, t, model, (0.4, 0.2, 0.2, 0.2))
                    else:
                        mask = sample(strat, cur.shape, n_pix, prev, prev_sig, w, rng, t)
                    rec, sig = model.predict(np.where(mask, 0, cur), mask, prev)
                    mt = compute_metrics(cur, rec, mask, sig)
                    rows.append({"seq": s, "t": t, "budget": b, "strategy": strat, "measured": float((~mask).mean()),
                                 "PSNR_missing": mt["PSNR"], "SSIM_missing": mt["SSIM"], "coverage_90": mt["coverage_90"],
                                 "full_RMSE": float(np.sqrt(np.mean((rec - cur) ** 2))),
                                 "full_PSNR": float(10 * np.log10((cur.max() - cur.min()) ** 2 / np.mean((rec - cur) ** 2)))})
                    prev2, prev, prev_sig = prev, rec, sig
        print("done", s, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "foveated.csv", index=False)
    tab = res.groupby(["budget", "strategy"])[["measured", "full_PSNR", "full_RMSE", "PSNR_missing", "coverage_90"]].mean().round(4)
    print(tab.to_string())
    return tab


if __name__ == "__main__":
    main()
