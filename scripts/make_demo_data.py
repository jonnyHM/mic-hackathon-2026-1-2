"""Precompute the frames for the interactive demo (demo/index.html).

    python scripts/make_demo_data.py --seq gwy2_s0 --frames 12

Replays a held-out sequence as a live microscope at 10 % and 25 % pixel budgets:
  line scan : evenly spaced rows, fusion("columns") reconstruction
  ours      : four-stage foveated pixels, fusion("scattered"); a reconstruction is stored after each stage
Each frame uses the previous reconstruction of the same method as prior (sequential, realistic).
Arrays are stored as zlib-compressed uint8 (base64) in demo/data.json together with the measured
per-frame numbers shown on the page.
"""
import argparse
import base64
import json
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "starter_kit")); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

from run_baselines import DAMAGES, damage, pick_frames, prev_path  # noqa: E402
from run_foveated import grid_pixels, sample  # noqa: E402
from src.data import index_dataset, load_frame  # noqa: E402
from src.fusion import FusionModel  # noqa: E402
from src.scan_planning import fit_drift_model  # noqa: E402

TOL = 0.02  # error-budget tolerance shown in the gauge: 2 % of the height range


def enc(a, lo=0.0, hi=1.0):
    q = np.clip(np.round((np.asarray(a, float) - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8)
    return base64.b64encode(zlib.compress(q.tobytes(), 9)).decode()


def stats(rec, sig, cur, mask):
    err = rec - cur
    e = np.abs(err)[mask]
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "psnr": float(10 * np.log10(1 / np.mean(err ** 2))),
            "cover": float(np.mean(e <= 1.645 * sig[mask])) if mask.any() else 1.0,
            "pred_exceed": float(np.mean(np.where(sig > 0, 2 * norm.sf(TOL / np.maximum(sig, 1e-12)), 0))),
            "real_exceed": float(np.mean(np.abs(err) > TOL))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="gwy2_s0")
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--out", default=str(ROOT / "demo" / "data.json"))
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
        for b in (0.10, 0.25):
            for m in (rng.random(c.shape) > b, ~grid_pixels(c.shape, int(b * c.size), r.t)):
                pi.append((np.where(m, 0, c), m, p, c))
    mr, mp = FusionModel("columns").fit(ri), FusionModel("scattered", resid="scattered").fit(pi)

    frames = [load_frame(p) for p in df[df.seq == a.seq].sort_values("t").path][: a.frames + 1]
    H, W = frames[0].shape
    out = {"seq": a.seq, "H": H, "W": W, "tol": TOL, "truth": [enc(f) for f in frames[1:]], "budgets": {}}
    for b in (0.10, 0.25):
        n = int(round(b * H * W))
        res = {"line": [], "ours": []}
        prev_l = prev_o = frames[0]
        sig_o = np.zeros((H, W))
        for t in range(1, len(frames)):
            cur = frames[t]
            # line scan
            ml = sample("rows_regular", (H, W), n, prev_l, None, w, np.random.default_rng(t), t)
            rl, sl = mr.predict(np.where(ml, 0, cur), ml, prev_l)
            rows = np.flatnonzero(~ml[:, 0])
            order = np.zeros((H, W)); order[rows] = (np.arange(len(rows)) + 1)[:, None] / len(rows)
            res["line"].append({"recon": [enc(rl)], "sigma": enc(sl, 0, 0.1), "order": enc(order),
                                "surprise": enc(np.abs(rl - prev_l), 0, 0.2), **stats(rl, sl, cur, ml)})
            # ours: four stages, store the reconstruction after each
            g = np.random.default_rng(t)
            stages, recs = (0.4, 0.2, 0.2, 0.2), []
            m = sample("pixels_foveated", (H, W), int(stages[0] * n), prev_o, sig_o, w, g, t)
            stage_of = np.where(~m, 1, 0).astype(float)
            done = stages[0]
            for k, frac in enumerate(stages[1:], start=2):
                rec, sig = mp.predict(np.where(m, 0, cur), m, prev_o); recs.append(rec)
                done += frac
                p = np.where(m, sig ** 2, 0).ravel()
                idx = g.choice(p.size, size=int(round(done * n)) - int((~m).sum()), replace=False, p=p / p.sum())
                m = m.copy(); m.ravel()[idx] = False
                stage_of.ravel()[idx] = k
            ro, so = mp.predict(np.where(m, 0, cur), m, prev_o); recs.append(ro)
            res["ours"].append({"recon": [enc(x) for x in recs], "sigma": enc(so, 0, 0.1), "order": enc(stage_of / 4),
                                "surprise": enc(np.abs(ro - prev_o), 0, 0.2), **stats(ro, so, cur, m)})
            prev_l, prev_o, sig_o = rl, ro, so
            print(f"budget {b} frame {t}: line {res['line'][-1]['psnr']:.1f} dB, ours {res['ours'][-1]['psnr']:.1f} dB", flush=True)
        out["budgets"][str(b)] = res
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    print("wrote", a.out, Path(a.out).stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
