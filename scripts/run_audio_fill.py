"""Audio-style gap filling for the pixel_runs damage (negative result, kept for the record).

    python scripts/run_audio_fill.py

Compares on the 24 benchmark test frames (pixel_runs masks, missing pixels only, official metrics):
row-wise linear interpolation, Burg AR forward/backward extrapolation (packet-loss concealment),
least-squares AR interpolation (Janssen et al. 1986), column-wise linear interpolation, the fusion
model, and a fusion/LSAR blend whose weight is chosen on the calibration sequence.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "starter_kit")); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import run_baselines as rb  # noqa: E402
from evaluate import compute_metrics  # noqa: E402
from src.ar_fill import ar_fill, lsar_fill  # noqa: E402
from src.data import index_dataset, load_frame  # noqa: E402
from src.fusion import FusionModel  # noqa: E402


def items(df, rows, pre, labels):
    out = []
    for r in rows.itertuples():
        c, p = load_frame(r.path), load_frame(rb.prev_path(df, r))
        for lab in labels:
            m, _ = rb.damage(c, lab, pre + f"{r.seq}_t{r.t:03d}")
            out.append((np.where(m, 0, c), m, p, c))
    return out


def line_interp(im, m, axis):
    out, a = im.copy(), np.moveaxis(im.copy(), axis, 0)
    mm = np.moveaxis(m, axis, 0); x = np.arange(a.shape[1])
    for i in range(a.shape[0]):
        if mm[i].any() and not mm[i].all():
            a[i, mm[i]] = np.interp(x[mm[i]], x[~mm[i]], a[i, ~mm[i]])
    return np.moveaxis(a, 0, axis) if axis else a


def main():
    df = index_dataset()
    test, cal = rb.pick_frames(df, "test", 24, None), rb.pick_frames(df, "cal", 8, None)
    fm = FusionModel("biharmonic").fit(items(df, cal, "cal_", list(rb.DAMAGES)))
    pc = [(fm.predict(im, m, p)[0], lsar_fill(im, m, 4)[0], m, c) for im, m, p, c in items(df, cal, "cal_", ["pixel_runs"])]
    ws = np.linspace(0, 1, 11)
    w = ws[int(np.argmin([np.mean([np.mean(((1 - w) * f + w * l - c)[m] ** 2) for f, l, m, c in pc]) for w in ws]))]
    res = {k: [] for k in ("row linear", "Burg AR extrapolation", "LSAR", "column linear", "fusion", f"fusion+LSAR blend (w={w:.1f})")}
    for im, m, p, c in items(df, test, "", ["pixel_runs"]):
        rl = line_interp(im, m, 0)
        ar, _, fl = ar_fill(im, m, 8)
        f = fm.predict(im, m, p)[0]
        l = lsar_fill(im, m, 4)[0]
        for k, rec in zip(res, (rl, np.where(fl, ar, rl), l, line_interp(im, m, 1), f, (1 - w) * f + w * l)):
            res[k].append(compute_metrics(c, rec, m)["PSNR"])
    for k, v in res.items():
        print(f"{k:28s} PSNR {np.mean(v):6.2f} dB")


if __name__ == "__main__":
    main()
