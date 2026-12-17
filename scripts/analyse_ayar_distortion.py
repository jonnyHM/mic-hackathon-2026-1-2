"""Scan time saved at the Ayar quality bar under scanner distortion (results of replicate_ayar_distortion.py).

    python scripts/analyse_ayar_distortion.py [--tau 0.05]

Q per set and the line-method savings come from results/replicate_ayar/summary.csv (undistorted).
For each distortion config and variant: masking f* where mean PSNR falls to Q, and the time saved there
with travel cost tau (src/scan_time.py). Writes results/replicate_ayar_distortion/summary.csv and
figures/replicate_ayar_distortion.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyse_ayar_time import crossing  # noqa: E402

ORDER = ["clean", "k0.01", "k0.03", "k0.1", "s0.25", "s0.5", "s1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=0.05)
    a = ap.parse_args()
    base = ROOT / "results"
    summ = pd.read_csv(base / "replicate_ayar" / "summary.csv")
    rows = []
    for s in ["test2020", "heldout2022"]:
        files = sorted((base / "replicate_ayar_distortion").glob(f"{s}_*.csv"))
        if not files:
            continue
        d = pd.concat([pd.read_csv(f) for f in files])
        d["tf"] = (d.hops + a.tau * d.extra) / (d.H * d.W)
        q = float(summ[(summ.set == s) & (summ.method == "unet_lines")].quality_threshold_dB.iloc[0])
        lines = float(summ[(summ.set == s) & (summ.method == "staged_lines")].scan_time_saved_at_threshold.iloc[0])
        g = d.groupby(["config", "method", "masking"])[["PSNR", "tf"]].mean()
        for (c, m), sub in g.groupby(level=[0, 1]):
            sub = sub.droplevel([0, 1])
            f = sub.index.values
            fs = crossing(f, sub.PSNR.values, q)
            saved = None if fs is None else float(1 - np.interp(fs, f, sub.tf.values))
            rows.append({"set": s, "config": c, "method": m, "tau": a.tau, "Q_dB": round(q, 2),
                         "PSNR_at_0.85": round(float(np.interp(0.85, f, sub.PSNR.values)), 2),
                         "masking_at_Q": None if fs is None else round(fs, 3),
                         "time_saved_at_Q": None if saved is None else round(saved, 3),
                         "lines_only_saved": lines, "their_saved": 0.2,
                         "note": "" if fs is None or fs > f.min() else "bar not met at smallest masking tested"})
    out = pd.DataFrame(rows)
    out.to_csv(base / "replicate_ayar_distortion" / "summary.csv", index=False)
    print(out.pivot_table(index=["config"], columns=["set", "method"], values="time_saved_at_Q")
          .reindex([c for c in ORDER if c in set(out.config)]).round(3).to_string())

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, s in zip(axes, ["test2020", "heldout2022"]):
        sub = out[out.set == s]
        cfgs = [c for c in ORDER if c in set(sub.config)]
        x = np.arange(len(cfgs))
        for j, (m, lab, col) in enumerate([("ours", "ours, 4 stages, single pixels", "#d62728"),
                                           ("ours_2st_runs8", "ours, 2 stages, runs of 8", "#8c564b")]):
            y = [100 * float(sub[(sub.config == c) & (sub.method == m)].time_saved_at_Q.fillna(0).iloc[0]) for c in cfgs]
            ax.bar(x + (j - 0.5) * 0.38, y, 0.38, color=col, label=lab)
            for xi, yi in zip(x, y):
                if yi == 0:
                    ax.text(xi + (j - 0.5) * 0.38, 2, "bar not\nreached", ha="center", fontsize=6, rotation=90)
        ax.axhline(100 * sub.lines_only_saved.iloc[0], color="#2ca02c", ls="--", label="ours, lines only (undistorted)")
        ax.axhline(20, color="#1f77b4", ls=":", label="their approach (undistorted)")
        ax.set_xticks(x); ax.set_xticklabels(cfgs)
        ax.set_title(f"{s}: scan time saved at their quality bar, tau = {a.tau}")
        ax.set_xlabel("kK: K px error per px jumped; sS: pass offset S px (assumed)")
        ax.grid(axis="y", alpha=0.3); ax.set_ylim(0, 100)
    axes[0].set_ylabel("scan time saved (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(); fig.subplots_adjust(bottom=0.24)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / "figures" / f"replicate_ayar_distortion.{ext}", dpi=200)


if __name__ == "__main__":
    main()
