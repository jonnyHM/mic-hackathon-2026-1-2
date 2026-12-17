"""Ayar-protocol sweep with a scan-path constraint and a travel-time model (src/scan_time.py).

    python scripts/replicate_ayar_time.py --set test2020 --max-frames 8
    python scripts/replicate_ayar_time.py --set heldout2022 --max-frames 8

Same sequential loop, data and models as replicate_ayar.py. For every frame we store the PSNR and the
path cost of the measured pixels (number of hops, summed jump length beyond neighbour moves) when the
pixels of each stage are visited in sparse-raster (serpentine) order. Variants of our method:
  ours            : 4 stages (0.4/0.2/0.2/0.2), waterfall, learned policy, single pixels      (as before)
  ours_runs4      : same, later stages measured as horizontal runs of 4 pixels                 (fewer jumps)
  ours_2st_runs8  : 2 stages (0.6/0.4), runs of 8 pixels                                        (fewer passes)
  ours_1pass      : 1 pass, foveated pixels from the waterfall prediction, no re-planning      (least travel)
  staged_lines    : staged row choice (3 passes over rows)                                     (raster only)
Line methods of the first sweep (random lines) are costed analytically in analyse_ayar_time.py.
Output: results/replicate_ayar_time/<set>.csv
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "starter_kit")); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from replicate_ayar import metrics, setup  # noqa: E402
from run_foveated import staged, staged_rows  # noqa: E402
from run_scan_planning import load_seq  # noqa: E402
from src.scan_time import path_cost  # noqa: E402

VARIANTS = {"ours": dict(stages=(0.4, 0.2, 0.2, 0.2), run=1),
            "ours_runs4": dict(stages=(0.4, 0.2, 0.2, 0.2), run=4),
            "ours_2st_runs8": dict(stages=(0.6, 0.4), run=8),
            "ours_1pass": dict(stages=(1.0,), run=1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["test2020", "heldout2022"], default="test2020")
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--masking", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95])
    ap.add_argument("--out", default=str(ROOT / "results" / "replicate_ayar_time"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df, test, w, m_rows, m_pix, policy, net = setup(a.set)
    rows = []
    for s in test:
        frames = load_seq(df, s, a.max_frames)
        H, W = frames[0].shape
        for f in a.masking:
            n_pix = int(round((1 - f) * H * W))
            n_rows = max(1, int(round((1 - f) * H)))
            names = list(VARIANTS) + ["staged_lines"]
            state = {k: (frames[0], frames[0], np.zeros((H, W))) for k in names}
            rngs = {k: np.random.default_rng(0) for k in names}
            for t in range(1, len(frames)):
                cur = frames[t]
                for k, v in VARIANTS.items():
                    prev2, prev, psig = state[k]
                    mo, parts = staged(cur, n_pix, prev, psig, w, rngs[k], t, m_pix, v["stages"], prev2=prev2,
                                       policy=policy, run=v["run"], return_stages=True)
                    rec, sig = m_pix.predict(np.where(mo, 0, cur), mo, prev)
                    state[k] = (prev, rec, sig)
                    hops, extra = path_cost(parts)
                    rows.append({"seq": s, "t": t, "masking": f, "method": k, "hops": hops, "extra": extra,
                                 "H": H, "W": W, **metrics(cur, rec)})
                prev2, prev, psig = state["staged_lines"]
                ms = staged_rows(cur, n_rows * W, prev, m_rows, t)
                rec, sig = m_rows.predict(np.where(ms, 0, cur), ms, prev)
                state["staged_lines"] = (prev, rec, sig)
                hops, extra = path_cost([~ms])
                rows.append({"seq": s, "t": t, "masking": f, "method": "staged_lines", "hops": hops,
                             "extra": extra + 2 * H, "H": H, "W": W, **metrics(cur, rec)})  # +2 returns to top
            print(f"{s} masking {f:.2f} done", flush=True)
            pd.DataFrame(rows).to_csv(out / f"{a.set}.csv", index=False)
    d = pd.DataFrame(rows)
    d["extra_per_px"] = d.extra / (d.H * d.W)
    print(d.groupby(["method", "masking"])[["PSNR", "extra_per_px"]].mean().unstack(0).round(3).to_string())


if __name__ == "__main__":
    main()
