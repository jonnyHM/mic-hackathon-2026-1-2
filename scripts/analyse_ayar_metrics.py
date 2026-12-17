"""Does the scan-time result hold with SSIM and Pearson correlation instead of PSNR?

    python scripts/analyse_ayar_metrics.py

Same protocol as scripts/analyse_ayar_time.py, but the quality bar is set per metric: the mean
metric of their approach (random lines + U-Net) at 20 % masking, its first break-point. For each
method we find the masking at which its mean metric falls to that bar, and the time saved there
(travel tau = 0.05, assumed; see src/scan_time.py). The challenge asks for MSE, PSNR, SSIM and
correlation; MSE gives the same bar as PSNR because PSNR = -10 log10(MSE) is monotonic.
Writes results/replicate_ayar_time/metrics.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyse_ayar_time import crossing  # noqa: E402

TAU = 0.05
METRICS = ["PSNR", "SSIM", "Pearson"]


def main():
    base = ROOT / "results"
    rows = []
    for s in ["test2020", "heldout2022"]:
        old = pd.read_csv(base / "replicate_ayar" / f"{s}.csv")
        new = pd.read_csv(base / "replicate_ayar_time" / f"{s}.csv")
        H = float(new.H.mean()); W = float(new.W.mean())
        new["tf"] = (new.hops + TAU * new.extra) / (new.H * new.W)
        g_old = old.groupby(["method", "masking"])[METRICS].mean()
        g_new = new[new.method != "staged_lines"].groupby(["method", "masking"])[METRICS + ["tf"]].mean()
        curves = {}
        for m in ["unet_lines", "fusion_lines", "staged_lines"]:
            d = g_old.loc[m]; f = d.index.values
            extra = f * H + (2 * H if m == "staged_lines" else 0.0)
            curves[m] = (f, d, 1 - f + TAU * extra / (H * W))
        for m in ["ours", "ours_2st_runs8"]:
            d = g_new.loc[m]; curves[m] = (d.index.values, d, d.tf.values)
        for metric in METRICS:
            q = float(g_old.loc[("unet_lines", 0.2), metric])
            for m, (f, d, tf) in curves.items():
                fs = crossing(f, d[metric].values, q)
                rows.append({"set": s, "metric": metric, "bar": round(q, 5), "method": m,
                             "masking_at_bar": None if fs is None else round(fs, 3),
                             "time_saved_at_bar": None if fs is None else round(float(1 - np.interp(fs, f, tf)), 3),
                             "note": "" if fs is None or fs < f.max() else "bar met at largest masking tested"})
    out = pd.DataFrame(rows)
    out.to_csv(base / "replicate_ayar_time" / "metrics.csv", index=False)
    print(out.pivot_table(index=["set", "method"], columns="metric", values="time_saved_at_bar").to_string())
    print(out[["set", "metric", "bar"]].drop_duplicates().to_string(index=False))


if __name__ == "__main__":
    main()
