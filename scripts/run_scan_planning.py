"""Sparse-scanning simulation on held-out sequences: which rows to scan, and how many.

    python scripts/run_scan_planning.py                 # both experiments, first 30 frames per test sequence
    python scripts/run_scan_planning.py --max-frames 10 # quick run

Realistic loop: frame 0 of each sequence is fully scanned; every later frame measures only some rows and
is reconstructed by the fusion model with the PREVIOUS RECONSTRUCTION as prior (not a clean frame).
The model used here is FusionModel(spatial="columns") because it is about 4x faster than the biharmonic
version and every frame is reconstructed several times in experiment B.

A. Fixed budget: rows chosen by regular / random / guided (learned drift variance) / hybrid strategies at
   25 % and 50 % of rows. Scored with evaluate.compute_metrics on the unmeasured pixels.
B. Error budget: the user sets a tolerance tol (fraction of the frame's height range). For each frame,
   scan 10 % of rows evenly, then repeatedly add the 5 % of rows with the largest calibrated variance
   until the model predicts that at most 10 % of the frame's pixels exceed tol, i.e.
   mean_x P(|error(x)| > tol) <= 0.10  with  error(x) ~ N(0, sigma(x)^2)  (sigma = 0 on measured pixels).
   Reports rows used (speed-up = 1 / fraction) and the realised fraction of pixels with |error| > tol.
   The nominal rule (stop at predicted 10 %) is conservative, so the stopping threshold is also
   calibrated on the cal sequence ('calibrated' rule): the largest threshold for which >= 90 % of cal
   frames still realise <= 10 % of pixels beyond tol. Both rules are reported on the test sequences.
Outputs: results/scan_planning/{fixed_budget,error_budget}.csv and summaries printed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter_kit"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

from evaluate import compute_metrics  # noqa: E402  (starter kit)
from run_baselines import DAMAGES, damage, pick_frames, prev_path  # noqa: E402
from src.data import IMAGE_DIR, index_dataset, load_frame  # noqa: E402
from src.fusion import FusionModel  # noqa: E402
from src.scan_planning import (fit_drift_model, rows_to_mask, run_sequence,  # noqa: E402
                               select_rows_guided, select_rows_regular)


def load_seq(df, seq, max_frames):
    g = df[df.seq == seq].sort_values("t").head(max_frames)
    return [load_frame(p) for p in g.path]


def calibrated_model(df, max_frames):
    """Fit on the cal sequence with clean previous frames, then refit on a sequential run of the cal
    sequence so that the uncertainty includes the error carried over from the previous reconstruction."""
    cal = pick_frames(df, "cal", 8, None)
    items = []
    for r in cal.itertuples():
        clean, prev = load_frame(r.path), load_frame(prev_path(df, r))
        for label in DAMAGES:
            m, _ = damage(clean, label, f"cal_{r.seq}_t{r.t:03d}")
            items.append((np.where(m, 0, clean), m, prev, clean))
    model = FusionModel(spatial="columns").fit(items)
    seq_items = []
    for s in df.loc[df.split == "cal", "seq"].unique():
        frames = load_seq(df, s, max_frames)
        for frac, strat in ((0.25, "regular"), (0.5, "random"), (0.1, "regular")):
            prev = frames[0]
            for t, mask, rec, sig in run_sequence(frames, model, strat, frac, seed=1):
                seq_items.append((np.where(mask, 0, frames[t]), mask, prev, frames[t]))
                prev = rec
    return FusionModel(spatial="columns").fit(items + seq_items)


def exceed_prob(sig, tol):
    with np.errstate(divide="ignore"):
        return np.where(sig > 0, 2 * norm.sf(tol / np.maximum(sig, 1e-12)), 0.0)


def error_budget_frame(cur, prev, model, tol, start=0.10, step=0.05, target=0.10, titrate=False):
    """titrate=True: like a titration, add many rows while far from the target and few near it:
    step = clip(step * (pred / target - 1), 1 %, 2 * step) of the rows."""
    H, W = cur.shape
    rows = select_rows_regular(H, max(1, int(round(start * H))), 0)
    while True:
        mask = rows_to_mask(rows, W)
        rec, sig = model.predict(np.where(mask, 0, cur), mask, prev)
        pred = float(exceed_prob(sig, tol).mean())
        if pred <= target or rows.all():
            return rows, mask, rec, sig, pred
        var = sig ** 2
        var[rows] = 0
        st = float(np.clip(step * (pred / target - 1), 0.01, 2 * step)) if titrate else step
        n = max(1, min(int(round(st * H)), int((~rows).sum())))
        rows = rows | select_rows_guided(var, n)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default=str(IMAGE_DIR))
    ap.add_argument("--out", default=str(ROOT / "results" / "scan_planning"))
    ap.add_argument("--max-frames", type=int, default=30)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5])
    ap.add_argument("--strategies", nargs="+", default=["regular", "random", "guided", "hybrid"])
    ap.add_argument("--tolerances", type=float, nargs="+", default=[0.01, 0.02, 0.05])
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50],
                    help="candidate stopping thresholds tried on the cal sequence")
    ap.add_argument("--skip", nargs="*", default=[], help="'fixed' and/or 'budget'")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = index_dataset(a.images)

    # drift-variance model from consecutive TRAINING frames
    tr = df[(df.split == "train") & (df.t >= 1)].sample(80, random_state=0)
    w = fit_drift_model((load_frame(prev_path(df, r)), load_frame(r.path)) for r in tr.itertuples())
    model = calibrated_model(df, a.max_frames)
    print("drift model weights", w, " distance-bin conformal factors", np.round(model.cal.c, 2))
    test_seqs = sorted(df.loc[df.split == "test", "seq"].unique())
    seqs = {s: load_seq(df, s, a.max_frames) for s in test_seqs}

    res = {}
    if "fixed" not in a.skip:
        rows = []
        for s, frames in seqs.items():
            for frac in a.fractions:
                for strat in a.strategies:
                    for t, mask, rec, sig in run_sequence(frames, model, strat, frac, w=w, seed=0):
                        mt = compute_metrics(frames[t], rec, mask, sig)
                        rows.append({"seq": s, "t": t, "fraction": frac, "strategy": strat,
                                     **{k: mt[k] for k in ("PSNR", "SSIM", "Pearson", "coverage_90",
                                                           "uncertainty_vs_error_Pearson")},
                                     "full_RMSE": float(np.sqrt(np.mean((rec - frames[t]) ** 2)))})
            print("fixed budget done:", s)
        fb = pd.DataFrame(rows)
        fb.to_csv(out / "fixed_budget.csv", index=False)
        res["fixed"] = fb.groupby(["fraction", "strategy"])[["PSNR", "SSIM", "coverage_90", "full_RMSE"]].mean().round(4)
        print(res["fixed"].to_string())

    if "budget" not in a.skip:
        def run_budget(seq_frames, tol, thr, titrate=False):
            out_rows, prev = [], seq_frames[0]
            for t in range(1, len(seq_frames)):
                r_, mask, rec, sig, pred = error_budget_frame(seq_frames[t], prev, model, tol, target=thr, titrate=titrate)
                err = np.abs(rec - seq_frames[t])
                out_rows.append({"t": t, "tol": tol, "stop_threshold": thr, "rows_fraction": float(r_.mean()),
                                 "predicted_exceed": pred, "realised_exceed": float((err > tol).mean()),
                                 "full_RMSE": float(np.sqrt(np.mean(err ** 2)))})
                prev = rec
            return out_rows

        # Calibrate the stopping threshold on the cal sequence: the largest threshold for which at least
        # 90 % of cal frames still realise <= 10 % of pixels beyond tol (the stated budget).
        cal_seq = load_seq(df, df.loc[df.split == "cal", "seq"].iloc[0], a.max_frames)
        thr_of = {}
        for tol in a.tolerances:
            ok = [thr for thr in a.thresholds
                  if np.mean([r["realised_exceed"] <= 0.10 for r in run_budget(cal_seq, tol, thr)]) >= 0.90]
            thr_of[tol] = max(ok) if ok else 0.10
        print("calibrated stopping thresholds:", thr_of)
        rows = []
        for s, frames in seqs.items():
            for tol in a.tolerances:
                for thr, rule, tit in ((0.10, "nominal", False), (thr_of[tol], "calibrated", False), (0.10, "titration", True)):
                    rows += [{"seq": s, "rule": rule, **r} for r in run_budget(frames, tol, thr, tit)]
            print("error budget done:", s)
        eb = pd.DataFrame(rows)
        eb.to_csv(out / "error_budget.csv", index=False)
        g = eb.groupby(["rule", "tol"])
        res["budget"] = pd.DataFrame({
            "rows_fraction_mean": g.rows_fraction.mean(), "speedup_mean": 1 / g.rows_fraction.mean(),
            "realised_exceed_mean": g.realised_exceed.mean(),
            "frames_meeting_budget": g.realised_exceed.apply(lambda x: float((x <= 0.10).mean())),
            "full_scans_needed": g.rows_fraction.apply(lambda x: float((x >= 1).mean()))}).round(4)
        print(res["budget"].to_string())
    return res


if __name__ == "__main__":
    main()
