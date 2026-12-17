"""Scan time saved at the Ayar quality bar, with travel time (src/scan_time.py).

    python scripts/analyse_ayar_time.py

Quality bar Q per set: from results/replicate_ayar/summary.csv (their approach, PSNR at its first
break-point). Time of a frame relative to a full raster = (hops + tau * extra) / (H * W).
  - random-line methods (unet_lines, fusion_lines; PSNR from results/replicate_ayar/<set>.csv):
    hops = (1 - f) H W, extra = skipped rows (vertical jumps), one pass
  - staged_lines (same source): 3 passes over rows, extra = skipped rows + 2 H returns
  - pixel variants: hops and extra measured per frame (results/replicate_ayar_time/<set>.csv)
For each method and tau: the masking f* at which mean PSNR falls to Q (linear interpolation between
grid points; PSNR decreases with f), and the time saved 1 - T(f*)/T_full there.
tau = lateral move time per pixel / hop period: assumed (the author gave none), so a range is reported.
Writes results/replicate_ayar_time/summary.csv and figures/replicate_ayar_time.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TAUS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]


def crossing(f, psnr, q):
    """Largest masking f with psnr >= q (linear interpolation); None if never reached."""
    f, psnr = np.asarray(f), np.asarray(psnr)
    ok = psnr >= q
    if not ok.any():
        return None
    i = np.flatnonzero(ok).max()
    if i == len(f) - 1:
        return float(f[i])
    return float(f[i] + (psnr[i] - q) / (psnr[i] - psnr[i + 1]) * (f[i + 1] - f[i]))


def main():
    base = ROOT / "results"
    summ = pd.read_csv(base / "replicate_ayar" / "summary.csv")
    rows, curves = [], {}
    for s in ["test2020", "heldout2022"]:
        q = float(summ[(summ.set == s) & (summ.method == "unet_lines")].quality_threshold_dB.iloc[0])
        old = pd.read_csv(base / "replicate_ayar" / f"{s}.csv")
        new = pd.read_csv(base / "replicate_ayar_time" / f"{s}.csv")
        H = float(new.H.mean()); W = float(new.W.mean())
        g_old = old.groupby(["method", "masking"]).PSNR.mean()
        new["tf0"] = new.hops / (new.H * new.W)
        new["ex"] = new.extra / (new.H * new.W)
        g_new = new[new.method != "staged_lines"].groupby(["method", "masking"])[["PSNR", "tf0", "ex"]].mean()
        meth = {}
        for m in ["unet_lines", "fusion_lines", "staged_lines"]:
            f = g_old[m].index.values
            passes_extra = 2 * H if m == "staged_lines" else 0.0
            meth[m] = (f, g_old[m].values, 1 - f, (f * H + passes_extra) / (H * W))
        for m in g_new.index.get_level_values(0).unique():
            d = g_new.loc[m]
            meth[m] = (d.index.values, d.PSNR.values, d.tf0.values, d.ex.values)
        for m, (f, p, tf0, ex) in meth.items():
            fs = crossing(f, p, q)
            for tau in TAUS:
                tf = tf0 + tau * ex
                curves[(s, m, tau)] = (1 - tf, p)
                saved = None if fs is None else float(1 - np.interp(fs, f, tf))
                rows.append({"set": s, "method": m, "tau": tau, "Q_dB": round(q, 2),
                             "masking_at_Q": None if fs is None else round(fs, 3),
                             "time_saved_at_Q": None if saved is None else round(saved, 3),
                             "note": "" if fs is None or fs < f.max() else "bar met at largest masking tested"})
    out = pd.DataFrame(rows)
    out.to_csv(base / "replicate_ayar_time" / "summary.csv", index=False)
    # break-even tau: largest tau at which the best variant of ours still saves more than a line method
    fine = np.round(np.arange(0, 2.0001, 0.005), 3)
    ours = [m for m in meth if m.startswith("ours")]
    be = []
    for s in ["test2020", "heldout2022"]:
        sub = [r for r in rows if r["set"] == s]
        q = sub[0]["Q_dB"]
        old = pd.read_csv(base / "replicate_ayar" / f"{s}.csv").groupby(["method", "masking"]).PSNR.mean()
        new = pd.read_csv(base / "replicate_ayar_time" / f"{s}.csv")
        new["tf0"] = new.hops / (new.H * new.W); new["ex"] = new.extra / (new.H * new.W)
        g = new.groupby(["method", "masking"])[["PSNR", "tf0", "ex"]].mean()
        best = []
        for tau in fine:
            v = []
            for m in ours:
                d = g.loc[m]; fs = crossing(d.index.values, d.PSNR.values, q)
                if fs is not None:
                    v.append(1 - np.interp(fs, d.index.values, d.tf0.values + tau * d.ex.values))
            best.append(max(v))
        best = np.array(best)
        for ref in ["unet_lines", "staged_lines"]:
            r = [x for x in sub if x["method"] == ref and x["tau"] == 0.0][0]["time_saved_at_Q"]
            above = fine[best > r]
            be.append({"set": s, "versus": ref, "their_saving": r, "break_even_tau": float(above.max()) if above.size else 0.0})
    be = pd.DataFrame(be)
    be.to_csv(base / "replicate_ayar_time" / "break_even.csv", index=False)
    print(be.to_string(index=False))
    print(out.pivot_table(index=["set", "method"], columns="tau", values="time_saved_at_Q").round(3).to_string())

    import matplotlib.pyplot as plt
    from src.scan_time import HOP_RATE_HZ, RETRACT_DELAY_S
    t_hop_ms = 1000 * (1 / HOP_RATE_HZ + RETRACT_DELAY_S)   # one hop period, about 17.2 ms
    show = {"unet_lines": ("Their approach (our re-implementation): skip random lines + U-Net", "#9a9a9a", "s"),
            "staged_lines": ("Ours, whole lines only (normal raster order)", "#5b8fd6", "^"),
            "ours": ("Ours, pixel scan (pipette travel between pixels charged)", "#1b2a4a", "o")}
    titles = {"test2020": "2020 test sequences", "heldout2022": "Unseen 2022 session"}
    tau0 = 0.05
    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, s in zip(axes, ["test2020", "heldout2022"]):
        sub = out[out.set == s]
        for m, (lab, c, mk) in show.items():
            d = sub[sub.method == m]
            ax.plot(d.tau * t_hop_ms, 100 * d.time_saved_at_Q.astype(float), marker=mk, color=c, lw=2, label=lab)
            y0 = 100 * float(d[d.tau == tau0].time_saved_at_Q.iloc[0])
            ax.annotate(f"{int(y0 + 0.5 - 1e-6)} %", (tau0 * t_hop_ms, y0), xytext=(6, 6), textcoords="offset points",
                        fontsize=12, color=c, fontweight="bold")
        ax.axvline(tau0 * t_hop_ms, color="0.5", ls="--", lw=1, zorder=0)
        ax.text(tau0 * t_hop_ms + 0.05, 3, f"value used in the results:\n{tau0 * t_hop_ms:.2f} ms per pixel",
                fontsize=10, color="0.35")
        ax.set_title(titles[s])
        ax.set_xlabel("Pipette move time per pixel (ms, assumed)")
        ax.set_ylim(0, 100); ax.set_xlim(left=0); ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Scan time saved at equal quality (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=1, fontsize=11, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.33)
    for ext in ("png", "pdf"):
        # no creation date in the PDF, so a re-run leaves the committed file unchanged
        fig.savefig(ROOT / "figures" / f"replicate_ayar_time.{ext}", dpi=200,
                    metadata={"CreationDate": None} if ext == "pdf" else None)

if __name__ == "__main__":
    main()
