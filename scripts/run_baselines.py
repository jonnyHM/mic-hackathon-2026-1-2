"""Benchmark the baselines on held-out sequences, scored with the official starter-kit evaluate.py.

    python scripts/run_baselines.py                      # defaults: 24 test frames, 7 damage types
    python scripts/run_baselines.py --n-test 6 --methods columns previous_frame   # quick run

Steps
1. Pick frames (t >= 1, so a previous frame exists) from the test and calibration sequences
   (src/data.py: TEST_SEQS, CAL_SEQS).
2. Damage each frame with every entry of DAMAGES using the starter kit's scar.make_mask.
   Writes out/clean/*.npy, out/scarred/*.npy, out/scarred/masks/*_mask.png, out/scarred/manifest.csv
   in the format evaluate.py reads.
3. Calibrate each method's uncertainty on the calibration frames (split conformal, 90 %).
4. Reconstruct the test frames: out/recon/<method>/*.npy and out/std/<method>/*.npy.
5. Score with evaluate.py (per-image CSV per method) and write out/summary.csv.

Assumption for previous_frame: the previous frame of the sequence is fully measured (clean).
In a real sparse-scan loop it would itself be a reconstruction, so this is an upper bound.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter_kit"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import evaluate  # noqa: E402  (starter kit)
from scar import apply_scar, make_mask, write_image  # noqa: E402  (starter kit)
from src.data import IMAGE_DIR, index_dataset, load_frame  # noqa: E402
from src.fusion import FusionModel  # noqa: E402
from src.inpaint import METHODS, NEEDS_PREV, conformal_scale  # noqa: E402

# models with their own calibration: name -> constructor (all need the previous frame)
MODELS = {
    "fusion": lambda: FusionModel(spatial="biharmonic"),
    "fusion_columns": lambda: FusionModel(spatial="columns"),
}

# label -> scar.py specs. Fractions are of image rows.
DAMAGES = {
    "random_rows_25": [("random_rows", {"fraction": 0.25})],
    "random_rows_50": [("random_rows", {"fraction": 0.50})],
    "random_rows_75": [("random_rows", {"fraction": 0.75})],
    "regular_rows_50": [("regular_rows", {"interval": 2})],
    "regular_rows_75": [("regular_rows", {"interval": 4, "keep_every": True})],
    "pixel_runs": [("pixel_runs", {"fraction_lines": 0.5, "length_range": (8, 14)})],
    "lakes": [("lakes", {"n_lakes": 4})],
}
# the kit's other damage families (scar.py defaults). Run with
# --damages cut lines blobs random_cols regular_cols fibonacci geometric --out results/baselines_extra
EXTRA_DAMAGES = {
    "cut": [("cut", {"frac": 0.8})],
    "lines": [("lines", {})],
    "blobs": [("blobs", {})],
    "random_cols": [("random_cols", {"fraction": 0.25})],
    "regular_cols": [("regular_cols", {"interval": 2})],
    "fibonacci": [("fibonacci", {"random_offset": True})],
    "geometric": [("geometric", {"random_offset": True})],
}
ALL_DAMAGES = {**DAMAGES, **EXTRA_DAMAGES}


def pick_frames(df, split, n, rng):
    """About n frames with t >= 1, spread evenly over the sequences of `split`."""
    seqs = sorted(df.loc[df.split == split, "seq"].unique())
    per = max(1, n // len(seqs))
    rows = []
    for s in seqs:
        g = df[(df.seq == s) & (df.t >= 1)].sort_values("t")
        idx = np.unique(np.linspace(0, len(g) - 1, min(per, len(g))).astype(int))
        rows.append(g.iloc[idx])
    return pd.concat(rows)


def prev_path(df, row):
    return df[(df.seq == row.seq) & (df.t == row.t - 1)].path.iloc[0]


def damage(img, label, key):
    seed = zlib.crc32(f"{key}|{label}".encode())
    mask = make_mask(img.shape, ALL_DAMAGES[label], seed=seed)
    return mask, seed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default=str(IMAGE_DIR))
    ap.add_argument("--out", default=str(ROOT / "results" / "baselines"))
    ap.add_argument("--n-test", type=int, default=24)
    ap.add_argument("--n-cal", type=int, default=8)
    ap.add_argument("--methods", nargs="+", default=list(METHODS) + ["fusion"])
    ap.add_argument("--damages", nargs="+", default=list(DAMAGES), choices=list(ALL_DAMAGES))
    ap.add_argument("--unet", default=str(ROOT / "results" / "unet" / "unet.pt"),
                    help="trained U-Net weights; adds methods 'unet' and 'fusion_unet' when the file exists")
    a = ap.parse_args(argv)
    if Path(a.unet).exists():
        from src.inpaint import interp_sigma
        from src.unet import load_unet, unet_fill
        net = load_unet(a.unet)

        def unet_spatial(image, mask, prev=None):
            rec, _ = unet_fill(net, image, mask)
            return rec, interp_sigma(image, mask)
        METHODS["unet"] = unet_spatial
        MODELS["fusion_unet"] = lambda: FusionModel(spatial=unet_spatial)
        a.methods += [m for m in ("unet", "fusion_unet") if m not in a.methods]

    out = Path(a.out)
    for d in ("clean", "scarred/masks"):
        (out / d).mkdir(parents=True, exist_ok=True)
    df = index_dataset(a.images)
    rng = np.random.default_rng(0)
    test = pick_frames(df, "test", a.n_test, rng)
    cal = pick_frames(df, "cal", a.n_cal, rng)
    print(f"{len(test)} test frames from {test.seq.nunique()} sequences, {len(cal)} calibration frames")

    # 1-2. damaged test set in evaluate.py's manifest format
    items = []  # (name, clean, prev, mask)
    with open(out / "scarred" / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["output", "source", "mask", "label", "coverage", "seed"])
        w.writeheader()
        for r in test.itertuples():
            stem = f"{r.seq}_t{r.t:03d}"
            clean = load_frame(r.path)
            prev = load_frame(prev_path(df, r))
            src = out / "clean" / f"{stem}.npy"
            np.save(src, clean)
            for label in a.damages:
                mask, seed = damage(clean, label, stem)
                name = f"{stem}__{label}"
                np.save(out / "scarred" / f"{name}.npy", apply_scar(clean, mask, fill="black"))
                write_image(out / "scarred" / "masks" / f"{name}_mask.png", mask.astype(np.uint8) * 255)
                w.writerow({"output": f"{name}.npy", "source": str(src.resolve()), "mask": f"masks/{name}_mask.png",
                            "label": label, "coverage": f"{mask.mean():.4f}", "seed": seed})
                items.append((name, clean, prev, mask))

    summary = []
    for m in a.methods:
        # 3. conformal calibration on the calibration sequence
        cal_items = []
        for r in cal.itertuples():
            clean = load_frame(r.path)
            prev = load_frame(prev_path(df, r)) if (m in NEEDS_PREV or m in MODELS) else None
            for label in a.damages:
                mask, _ = damage(clean, label, f"cal_{r.seq}_t{r.t:03d}")
                cal_items.append((np.where(mask, 0, clean), mask, prev, clean))
        if m in MODELS:
            model = MODELS[m]().fit(cal_items)
            f, c = model.predict, 1.0  # sigma is calibrated inside the model
        else:
            f = METHODS[m]
            errs, sigs = [], []
            for img, mask, prev, clean in cal_items:
                rec, sig = f(img, mask, prev)
                errs.append(np.abs(rec - clean)[mask])
                sigs.append(sig[mask])
            c = conformal_scale(errs, sigs)
        # 4. reconstruct test frames
        rdir, sdir = out / "recon" / m, out / "std" / m
        rdir.mkdir(parents=True, exist_ok=True)
        sdir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        for name, clean, prev, mask in items:
            rec, sig = f(np.where(mask, 0, clean), mask, prev if (m in NEEDS_PREV or m in MODELS) else None)
            np.save(rdir / f"{name}.npy", rec.astype(np.float32))
            np.save(sdir / f"{name}.npy", (c * sig).astype(np.float32))
        sec = (time.perf_counter() - t0) / len(items)
        # 5. official scoring
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate.main(["--manifest", str(out / "scarred" / "manifest.csv"), "--recon", str(rdir),
                           "--uncertainty", str(sdir), "--out", str(out / f"evaluation_{m}.csv")])
        ev = pd.read_csv(out / f"evaluation_{m}.csv")
        ev["method"], ev["conformal_c"], ev["sec_per_image"] = m, c, sec
        summary.append(ev)
        print(f"{m:15s} calibrated c={c:.3g}  {sec:.3f} s/image  mean PSNR={ev.PSNR.mean():.2f} dB")

    allv = pd.concat(summary, ignore_index=True)
    allv.to_csv(out / "all_images.csv", index=False)
    cols = ["PSNR", "SSIM", "Pearson", "gradient_Pearson", "spectrum_error", "coverage_90",
            "uncertainty_vs_error_Pearson", "missing_fraction"]
    tab = allv.groupby(["label", "method"])[cols].mean().round(4)
    tab.to_csv(out / "summary.csv")
    print(tab.to_string())
    return tab


if __name__ == "__main__":
    main()
