"""Break-points and scan time saved at equal quality from replicate_ayar.py outputs.

    python scripts/analyse_ayar.py

1. For each method, mean PSNR vs masking fraction; 3-segment piecewise-linear fit (exhaustive search of
   the two break-points on the masking grid), as in Ayar et al. 2025.
2. Quality threshold Q = mean PSNR of their approach (unet_lines) at its first break-point.
   Scan time saved by each method = largest masking fraction whose mean PSNR is still >= Q
   (linear interpolation between grid points).
Writes results/replicate_ayar/summary.csv and figures/replicate_ayar.png
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.plotting import save_fig  # noqa: E402

D = ROOT / "results" / "replicate_ayar"
NAMES = {"unet_lines": "their approach: random lines + U-Net", "fusion_lines": "random lines + our fusion filler",
         "staged_lines": "ours, lines only (staged)", "ours": "ours: staged foveated + learned"}


def three_segments(x, y):
    best = (np.inf, None)
    for i in range(1, len(x) - 2):
        for j in range(i + 1, len(x) - 1):
            sse = 0
            for lo, hi in ((0, i), (i, j), (j, len(x) - 1)):
                xs, ys = x[lo:hi + 1], y[lo:hi + 1]
                c = np.polyfit(xs, ys, 1)
                sse += np.sum((np.polyval(c, xs) - ys) ** 2)
            if sse < best[0]:
                best = (sse, (x[i], x[j]))
    return best[1]


def saved_at(x, y, q):
    """Largest x with y >= q, interpolated (y decreasing in x)."""
    ok = y >= q
    if not ok.any():
        return 0.0
    k = np.flatnonzero(ok).max()
    if k == len(x) - 1:
        return float(x[-1])
    return float(x[k] + (x[k + 1] - x[k]) * (y[k] - q) / (y[k] - y[k + 1]))


rows = []
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, name in zip(axes, ("test2020", "heldout2022")):
    p = D / f"{name}.csv"
    if not p.exists():
        continue
    d = pd.read_csv(p)
    m = d.groupby(["method", "masking"]).PSNR.mean().unstack(0)
    x = m.index.values
    bp = three_segments(x, m["unet_lines"].values)
    q = float(np.interp(bp[0], x, m["unet_lines"].values))
    for meth in NAMES:
        y = m[meth].values
        b = three_segments(x, y)
        rows.append({"set": name, "method": meth, "break_points": f"{b[0]:.1f}, {b[1]:.1f}",
                     "quality_threshold_dB": round(q, 2), "scan_time_saved_at_threshold": round(saved_at(x, y, q), 3),
                     "PSNR_at_30pct": round(float(np.interp(0.3, x, y)), 2), "PSNR_at_63pct": round(float(np.interp(0.63, x, y)), 2)})
        ax.plot(100 * x, y, "o-", label=NAMES[meth])
    ax.axhline(q, color="k", ls="--", lw=1)
    ax.set(title=name, xlabel="scan time saved = pixels skipped (%)", ylabel="PSNR whole image (dB)")
axes[0].legend(fontsize=8)
fig.tight_layout()
save_fig(fig, "replicate_ayar")
s = pd.DataFrame(rows)
s.to_csv(D / "summary.csv", index=False)
print(s.to_string(index=False))
