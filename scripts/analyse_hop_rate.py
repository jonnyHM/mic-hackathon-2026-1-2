"""Scan time saved after scanner distortion, across the author's hop-rate range (50-120 Hz).

    python scripts/analyse_hop_rate.py

Uses the per-frame hop counts and jump lengths of the distortion sweep
(results/replicate_ayar_distortion/*.csv, scripts/replicate_ayar_distortion.py) and the time model of
src/scan_time.py, with the hop rate as a variable instead of the 66 Hz average:
    t_hop = 1 / f_hop + 2 ms retract delay          (challenge author, personal communication)
    frame time = n_hops * t_hop + extra_px * t_move
t_move = time to move the retracted pipette by one pixel. The author gave no value, so it is assumed:
0.86 ms/px (= tau 0.05 at 66 Hz, as in the rest of the repo), with half and double reported.
A faster hop rate makes each hop shorter, so travel weighs more (tau = t_move / t_hop grows).
Line methods (their approach, ours lines only) use the same model: one hop per measured pixel plus the
vertical jumps over skipped rows (analyse_ayar_time.py); they are not distorted (normal raster order).
Quality bar = their approach's PSNR at its first break-point (results/replicate_ayar/summary.csv).
Writes results/replicate_ayar_distortion/hop_rate.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyse_ayar_time import crossing  # noqa: E402

RETRACT_S = 0.002
HOP_RATES = [50.0, 66.0, 120.0]
T_MOVE_MS = {"half": 0.4289, "assumed": 0.8577, "double": 1.7155}  # 0.05 * t_hop(66 Hz) = 0.8577 ms
CONFIGS = {"clean": "none", "k0.01": "overshoot 0.01 px/px", "k0.03": "overshoot 0.03 px/px",
           "k0.1": "overshoot 0.1 px/px", "s0.25": "pass offset 0.25 px", "s0.5": "pass offset 0.5 px",
           "s1": "pass offset 1 px"}


def main():
    base = ROOT / "results"
    summ = pd.read_csv(base / "replicate_ayar" / "summary.csv")
    rows = []
    for s in ["test2020", "heldout2022"]:
        d = pd.concat([pd.read_csv(f) for f in sorted((base / "replicate_ayar_distortion").glob(f"{s}_*.csv"))])
        old = pd.read_csv(base / "replicate_ayar" / f"{s}.csv").groupby(["method", "masking"]).PSNR.mean()
        q = float(summ[(summ.set == s) & (summ.method == "unet_lines")].quality_threshold_dB.iloc[0])
        H = float(d.H.mean()); W = float(d.W.mean())
        for f_hop in HOP_RATES:
            t_hop = 1.0 / f_hop + RETRACT_S
            full_min = H * W * t_hop / 60
            for speed, t_move in T_MOVE_MS.items():
                tau = t_move / 1000 / t_hop
                rec = {"set": s, "hop_rate_Hz": f_hop, "t_move": speed, "tau": round(tau, 4),
                       "full_frame_min": round(full_min, 1)}
                for m, extra_rows in [("unet_lines", 0.0), ("staged_lines", 2 * H)]:
                    g = old[m]; f = g.index.values
                    tf = (1 - f) + tau * (f * H + extra_rows) / (H * W)
                    fs = crossing(f, g.values, q)
                    rec[f"saved_{m}"] = round(float(1 - np.interp(fs, f, tf)), 3)
                d["tf"] = (d.hops + tau * d.extra) / (d.H * d.W)
                g = d.groupby(["config", "method", "masking"])[["PSNR", "tf"]].mean()
                for c in CONFIGS:
                    best = None
                    for m in ["ours", "ours_2st_runs8"]:
                        sub = g.loc[(c, m)]
                        fs = crossing(sub.index.values, sub.PSNR.values, q)
                        if fs is not None and fs > sub.index.min():
                            sv = float(1 - np.interp(fs, sub.index.values, sub.tf.values))
                            best = sv if best is None else max(best, sv)
                    rec[f"saved_ours_{c}"] = None if best is None else round(best, 3)
                rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(base / "replicate_ayar_distortion" / "hop_rate.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
