"""Headline figure: same frame, same 10 % pixel budget, line skipping vs foveated sampling.

    python scripts/make_headline_figure.py [--seq gwy2_s0 --t 12 --budget 0.10]

Uses the clean previous frame as prior (single-frame illustration); the sequential numbers are in
results/foveated/foveated.csv. Writes figures/headline_rows_vs_foveated.png/.pdf
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "starter_kit")); sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from run_baselines import DAMAGES, damage, pick_frames, prev_path  # noqa: E402
from run_foveated import grid_pixels, sample  # noqa: E402
from src.data import index_dataset, load_frame  # noqa: E402
from src.fusion import FusionModel  # noqa: E402
from src.plotting import save_fig  # noqa: E402
from src.scan_planning import fit_drift_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seq", default="gwy2_s0"); ap.add_argument("--t", type=int, default=12)
ap.add_argument("--budget", type=float, default=0.10)
a = ap.parse_args()
df = index_dataset()
tr = df[(df.split == "train") & (df.t >= 1)].sample(80, random_state=0)
w = fit_drift_model((load_frame(prev_path(df, r)), load_frame(r.path)) for r in tr.itertuples())
cal = pick_frames(df, "cal", 8, None)
ri, pi = [], []
rng = np.random.default_rng(1)
for r in cal.itertuples():
    c, p = load_frame(r.path), load_frame(prev_path(df, r))
    for label in DAMAGES:
        m, _ = damage(c, label, f"cal_{r.seq}_t{r.t:03d}"); ri.append((np.where(m, 0, c), m, p, c))
    for m in (rng.random(c.shape) > a.budget, ~grid_pixels(c.shape, int(a.budget * c.size), r.t)):
        pi.append((np.where(m, 0, c), m, p, c))
mr, mp = FusionModel("columns").fit(ri), FusionModel("scattered", resid="scattered").fit(pi)
row = df[(df.seq == a.seq) & (df.t == a.t)].iloc[0]
cur, prev = load_frame(row.path), load_frame(prev_path(df, row))
n = int(round(a.budget * cur.size))
panels = []
for name, strat, model in (("line skipping", "rows_regular", mr), ("foveated pixels (ours)", "pixels_foveated", mp)):
    mask = sample(strat, cur.shape, n, prev, np.zeros_like(prev), w, np.random.default_rng(0), a.t)
    rec, sig = model.predict(np.where(mask, 0, cur), mask, prev)
    rmse = float(np.sqrt(np.mean((rec - cur) ** 2)))
    panels.append((name, mask, rec, np.abs(rec - cur), rmse))
emax = float(np.percentile(np.concatenate([p[3].ravel() for p in panels]), 99.5))
fig, ax = plt.subplots(2, 5, figsize=(18, 6.6))
for x in ax.flat:
    x.set_xticks([]); x.set_yticks([])
ax[0, 0].imshow(cur, cmap="gray"); ax[0, 0].set_title("full scan (truth)")
ax[1, 0].axis("off")
ax[1, 0].text(0.0, 0.5, f"Same scan budget:\n{int(a.budget*100)} % of pixels\n\nRMSE (% of height range)\n"
              + "\n".join(f"{p[0]}: {100*p[4]:.2f}" for p in panels), fontsize=11, va="center")
for k, (name, mask, rec, err, rmse) in enumerate(panels):
    ax[0, 1 + 2 * k].imshow(~mask, cmap="gray"); ax[0, 1 + 2 * k].set_title(f"{name}: scanned pixels")
    ax[0, 2 + 2 * k].imshow(rec, cmap="gray", vmin=cur.min(), vmax=cur.max()); ax[0, 2 + 2 * k].set_title("reconstruction")
    im = ax[1, 2 + 2 * k].imshow(err, cmap="magma", vmin=0, vmax=emax); ax[1, 2 + 2 * k].set_title(f"|error|, RMSE {100*rmse:.2f} %")
    ax[1, 1 + 2 * k].axis("off")
fig.colorbar(im, ax=ax[1, 4], fraction=0.046)
fig.tight_layout()
print(save_fig(fig, "headline_rows_vs_foveated"), [(p[0], round(100 * p[4], 2)) for p in panels])
