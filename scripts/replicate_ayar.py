"""Replicate the evaluation protocol of Ayar et al., Small Methods 2025 (PMC12716206) on our data.

    python scripts/replicate_ayar.py --set test2020 --max-frames 12
    python scripts/replicate_ayar.py --set heldout2022 --max-frames 12

Their protocol (as described in the paper): random scan-line masks at increasing masking fractions;
PSNR, MSE, SSIM and Pearson on the reconstructed image; break-points of the metric-vs-masking curve by
segmented linear regression with 3 segments; scan time saved = masking fraction (19 min 19 s -> 13 min 31 s
at 30 % masking). We run the same sweep (masking 10 ... 90 %) for:
  unet_lines    : random line masks + our re-implementation of their partial-conv U-Net, frame by frame
  fusion_lines  : random line masks + our fusion filler (previous reconstruction as prior)
  staged_lines  : our staged line choice (raster-only instruments) + fusion
  ours          : staged foveated pixels + waterfall + learned policy + fusion (hopping mode)
Whole-image metrics as in their paper; images in [0, 1] per file. Output: results/replicate_ayar/<set>.csv
"""
import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "starter_kit")); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from skimage.metrics import structural_similarity  # noqa: E402

from run_baselines import DAMAGES, damage, pick_frames, prev_path  # noqa: E402
from run_foveated import foveated_pixels, grid_pixels, staged, staged_rows  # noqa: E402
from run_scan_planning import load_seq  # noqa: E402
from src.data import index_dataset, load_frame  # noqa: E402
from src.fusion import FusionModel  # noqa: E402
from src.policy import LearnedPolicy  # noqa: E402
from src.scan_planning import fit_drift_model, predicted_variance, rows_to_mask, select_rows_random  # noqa: E402
from src.unet import load_unet, unet_fill  # noqa: E402

SETS = {"test2020": ["gwy2_s0", "gwyp_s0", "sicm2020_s3"],
        "heldout2022": ["sicm2022_s0", "sicm2022_s6", "sicm2022_s7", "sicm2022_s8"]}


def metrics(gt, rec):
    mse = float(np.mean((gt - rec) ** 2))
    return {"MSE": mse, "PSNR": float(10 * np.log10(1.0 / mse)),
            "SSIM": float(structural_similarity(gt, rec, data_range=1.0)),
            "Pearson": float(np.corrcoef(gt.ravel(), rec.ravel())[0, 1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), default="test2020")
    ap.add_argument("--max-frames", type=int, default=12)
    ap.add_argument("--masking", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ap.add_argument("--out", default=str(ROOT / "results" / "replicate_ayar"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df, test, w, m_rows, m_pix, policy, net = setup(a.set)
    run(a, out, df, test, w, m_rows, m_pix, policy, net)


def setup(set_name):
    """Index, drift model, fusion models, learned policy and U-Net for one evaluation set."""
    df = index_dataset()
    test = SETS[set_name]
    if set_name == "heldout2022":  # unseen session: remove the whole family from training
        df.loc[df.family == "sicm2022", "split"] = "unused"
    df.loc[df.seq.isin(test), "split"] = "test"

    net = load_unet(ROOT / "results" / "unet" / "unet.pt")
    cache = ROOT / "models" / f"ayar_{set_name}.pkl"
    if cache.exists():  # trained drift model, fusion calibrations and policy, saved by an earlier run
        with open(cache, "rb") as fh:
            w, m_rows, m_pix, policy = pickle.load(fh)
        print(f"models loaded from {cache} (delete it to retrain)", flush=True)
        return df, test, w, m_rows, m_pix, policy, net
    tr = df[(df.split == "train") & (df.t >= 1)].sample(80, random_state=0)
    w = fit_drift_model((load_frame(prev_path(df, r)), load_frame(r.path)) for r in tr.itertuples())
    cal = pick_frames(df, "cal", 8, None)
    g = np.random.default_rng(1)
    ri, pi = [], []
    for r in cal.itertuples():
        c, p = load_frame(r.path), load_frame(prev_path(df, r))
        for label in DAMAGES:
            m, _ = damage(c, label, f"cal_{r.seq}_t{r.t:03d}"); ri.append((np.where(m, 0, c), m, p, c))
        for b in (0.1, 0.25, 0.5):
            for m in (g.random(c.shape) > b, ~grid_pixels(c.shape, int(b * c.size), r.t)):
                pi.append((np.where(m, 0, c), m, p, c))
    m_rows, m_pix = FusionModel("columns").fit(ri), FusionModel("scattered", resid="scattered").fit(pi)
    tr2 = df[(df.split == "train") & (df.t >= 1)].sample(60, random_state=1)
    ex, g2 = [], np.random.default_rng(2)
    for r in tr2.itertuples():
        c, p = load_frame(r.path), load_frame(prev_path(df, r))
        for b in (0.1, 0.25):
            m = ~foveated_pixels(predicted_variance(p, np.zeros_like(p), w), int(float(g2.choice([0.3, 0.4, 0.6])) * b * c.size), g2)
            rec, sig = m_pix.predict(np.where(m, 0, c), m, p); ex.append((rec, sig, m, p, c))
    policy = LearnedPolicy(w).fit(ex)
    cache.parent.mkdir(exist_ok=True)
    with open(cache, "wb") as fh:
        pickle.dump((w, m_rows, m_pix, policy), fh)
    print(f"models trained and saved to {cache}", flush=True)
    return df, test, w, m_rows, m_pix, policy, net


def run(a, out, df, test, w, m_rows, m_pix, policy, net):
    rows = []
    for s in test:
        frames = load_seq(df, s, a.max_frames)
        H, W = frames[0].shape
        for f in a.masking:
            n_pix = int(round((1 - f) * H * W))
            n_rows = max(1, int(round((1 - f) * H)))
            state = {k: (frames[0], frames[0], np.zeros((H, W))) for k in ("fusion_lines", "staged_lines", "ours")}
            rng = np.random.default_rng(0)
            for t in range(1, len(frames)):
                cur = frames[t]
                lines = rows_to_mask(select_rows_random(H, n_rows, rng), W)
                res = {"unet_lines": unet_fill(net, np.where(lines, 0, cur), lines)[0]}
                prev2, prev, psig = state["fusion_lines"]
                rec, sig = m_rows.predict(np.where(lines, 0, cur), lines, prev); res["fusion_lines"] = rec
                state["fusion_lines"] = (prev, rec, sig)
                prev2, prev, psig = state["staged_lines"]
                ms = staged_rows(cur, n_rows * W, prev, m_rows, t)
                rec, sig = m_rows.predict(np.where(ms, 0, cur), ms, prev); res["staged_lines"] = rec
                state["staged_lines"] = (prev, rec, sig)
                prev2, prev, psig = state["ours"]
                mo = staged(cur, n_pix, prev, psig, w, rng, t, m_pix, (0.4, 0.2, 0.2, 0.2), prev2=prev2, policy=policy)
                rec, sig = m_pix.predict(np.where(mo, 0, cur), mo, prev); res["ours"] = rec
                state["ours"] = (prev, rec, sig)
                for k, v in res.items():
                    rows.append({"seq": s, "t": t, "masking": f, "method": k, **metrics(cur, v)})
            print(f"{s} masking {f:.1f} done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out / f"{a.set}.csv", index=False)
    print(d.groupby(["method", "masking"])[["PSNR", "SSIM", "Pearson"]].mean().unstack(0).round(3).to_string())


if __name__ == "__main__":
    main()
