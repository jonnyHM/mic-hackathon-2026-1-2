"""Challenge 1.2 dataset: index the SICM/SPM master images into time sequences and load frames.

Expected layout: the challenge Images.zip unpacked so that the images sit in data/Images/.
Every master is a single-channel height map. Each file is min-max scaled on its own
(16-bit files span 0..65535, 8-bit RGB files have R == G == B), so absolute heights are lost
and two consecutive frames can differ by an offset and a scale factor.
"""
from __future__ import annotations

import datetime as dt
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import DATA_DIR

IMAGE_DIR = DATA_DIR / "Images"
EXTS = {".png", ".tif", ".tiff"}
MAX_GAP_MIN = 90  # a longer pause between two timestamped files starts a new sequence

# Held-out sequences. Test = unseen cells/sessions, cal = conformal calibration of the uncertainty.
TEST_SEQS = ("sicm2020_s3", "gwyp_s0", "gwy2_s0")
CAL_SEQS = ("sicm2020_s1",)


def unzip_images(zip_path: str | Path, dest: str | Path = DATA_DIR) -> Path:
    """Unpack Images.zip into data/ (creates data/Images/). Returns the image folder."""
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    return Path(dest) / "Images"


def _family(name: str):
    """(family, frame number, timestamp or None) from a file name."""
    m = re.match(r"(\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d)__(\d+)", name)
    if m:
        t = dt.datetime.strptime(m.group(1), "%Y-%m-%d_%H-%M-%S")
        fam = "sicm2020" if name.endswith(".png") else "sicm2022"
        return fam, int(m.group(2)), t
    m = re.match(r"^(\d+)\.gwy( \(2\))?\.tiff?$", name)
    if m:
        if m.group(2):
            return "gwyp", int(m.group(1)), None           # "NNN.gwy (2).tiff", 200x300
        return ("gwy3" if len(m.group(1)) == 3 else "gwy2"), int(m.group(1)), None
    return None


def index_dataset(image_dir: str | Path = IMAGE_DIR) -> pd.DataFrame:
    """One row per master image: path, family, seq (sequence id), t (position in sequence),
    time, H, W, split ('train' | 'cal' | 'test').

    Sequences: timestamped families are split where the pause exceeds MAX_GAP_MIN minutes or
    the frame counter goes back; untimed families (gwy*) are one sequence each, ordered by number.
    """
    from PIL import Image

    rows = []
    for p in sorted(Path(image_dir).iterdir()):
        if p.suffix.lower() not in EXTS:
            continue
        info = _family(p.name)
        if info is None:
            continue
        with Image.open(p) as im:
            W, H = im.size
        rows.append({"path": str(p), "name": p.name, "family": info[0], "frame": info[1],
                     "time": info[2], "H": H, "W": W})
    df = pd.DataFrame(rows)
    out = []
    for fam, g in df.groupby("family", sort=True):
        g = g.sort_values(["time", "frame"] if g["time"].notna().all() else ["frame"]).reset_index(drop=True)
        seq, prev = 0, None
        ids = []
        for _, r in g.iterrows():
            if prev is not None and r["time"] is not None and not pd.isna(r["time"]):
                gap = (r["time"] - prev["time"]).total_seconds() / 60
                if gap > MAX_GAP_MIN or r["frame"] < prev["frame"] or (r["H"], r["W"]) != (prev["H"], prev["W"]):
                    seq += 1
            ids.append(f"{fam}_s{seq}")
            prev = r
        g["seq"] = ids
        g["t"] = g.groupby("seq").cumcount()
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    df["split"] = np.where(df["seq"].isin(TEST_SEQS), "test", np.where(df["seq"].isin(CAL_SEQS), "cal", "train"))
    return df


def load_frame(path: str | Path) -> np.ndarray:
    """Load one master as a 2D float32 array in [0, 1] (divided by the dtype maximum)."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path).astype(np.float32)
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        a = tifffile.imread(path)
    else:
        from PIL import Image
        a = np.asarray(Image.open(path))
    if a.ndim == 3:
        a = a[..., 0]
    scale = float(np.iinfo(a.dtype).max) if np.issubdtype(a.dtype, np.integer) else 1.0
    return (a.astype(np.float32) / scale)


def sequence_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Frames, shape, split and median time step per sequence."""
    def dt_min(g):
        t = g["time"].dropna()
        return float(np.median(np.diff(t.values).astype("timedelta64[s]").astype(float)) / 60) if len(t) > 1 else np.nan
    rows = [{"seq": s, "family": g["family"].iloc[0], "frames": len(g), "shape": f"{g['H'].iloc[0]}x{g['W'].iloc[0]}",
             "split": g["split"].iloc[0], "median_dt_min": dt_min(g)} for s, g in df.groupby("seq", sort=False)]
    return pd.DataFrame(rows)
