"""Train the partial-convolution U-Net (src/unet.py) on the TRAINING sequences.

    python scripts/train_unet.py --minutes 25        # CPU; stops after the time limit
    python scripts/train_unet.py --device cuda --channels 64 128 256 512 --minutes 90   # Colab GPU, full width

Patches of 128x128 px are cut from the 439 training frames, flipped at random, and damaged on the fly with
the starter kit's scar.make_mask using the same damage families as the benchmark (random rows 10-80 %,
regular rows, pixel runs, lakes) with random settings. Loss 0.96*(1-SSIM) + 0.04*MSE on standardised
heights, as in Ayar et al. 2025. Batch 16, Adam, lr 5e-4. Default channels 16..128 (CPU budget). Weights -> results/unet/unet.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter_kit"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from scar import make_mask  # noqa: E402
from src.data import IMAGE_DIR, index_dataset, load_frame  # noqa: E402
from src.unet import PartialUNet, ssim_loss  # noqa: E402


def random_spec(rng):
    k = rng.integers(4)
    if k == 0:
        return [("random_rows", {"fraction": float(rng.uniform(0.1, 0.8))})]
    if k == 1:
        iv = int(rng.integers(2, 5))
        return [("regular_rows", {"interval": iv, "keep_every": bool(rng.integers(2)), "offset": int(rng.integers(iv))})]
    if k == 2:
        return [("pixel_runs", {"fraction_lines": float(rng.uniform(0.2, 0.8)), "length_range": (8, 14)})]
    return [("lakes", {"n_lakes": int(rng.integers(2, 8))})]


def batch(frames, rng, n=16, size=128):
    xs, ms, ys = [], [], []
    for _ in range(n):
        f = frames[rng.integers(len(frames))]
        i, j = rng.integers(f.shape[0] - size + 1), rng.integers(f.shape[1] - size + 1)
        p = f[i:i + size, j:j + size]
        if rng.random() < 0.5:
            p = p[::-1]
        if rng.random() < 0.5:
            p = p[:, ::-1]
        miss = make_mask(p.shape, random_spec(rng), seed=int(rng.integers(2**31)))
        valid = ~miss
        mu, sd = p[valid].mean(), p[valid].std() + 1e-6
        z = (p - mu) / sd
        xs.append(np.where(miss, 0, z)); ms.append(valid); ys.append(z)
    t = lambda a: torch.from_numpy(np.stack(a).astype(np.float32))[:, None]  # noqa: E731
    return t(xs), t(ms), t(ys)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default=str(IMAGE_DIR))
    ap.add_argument("--out", default=str(ROOT / "results" / "unet" / "unet.pt"))
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--steps", type=int, default=10**9)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--channels", type=int, nargs=4, default=[16, 32, 64, 128])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=500, help="checkpoint every N steps (survives a Colab disconnect)")
    ap.add_argument("--resume", action="store_true", help="continue from --out if it exists")
    a = ap.parse_args(argv)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    df = index_dataset(a.images)
    frames = [load_frame(p) for p in df[df.split == "train"].path]
    print(len(frames), "training frames")
    model = PartialUNet(ch=tuple(a.channels)).to(a.device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    t0, step, log = time.time(), 0, []
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    def save():
        torch.save({"state_dict": model.state_dict(), "opt": opt.state_dict(), "channels": a.channels,
                    "steps": step, "minutes": (time.time() - t0) / 60}, a.out)

    if a.resume and Path(a.out).exists():
        ck = torch.load(a.out, map_location=a.device)
        model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"]); step = ck["steps"]
        print("resumed at step", step)
    while step < a.steps and time.time() - t0 < 60 * a.minutes:
        x, m, y = (v.to(a.device) for v in batch(frames, rng, n=a.batch))
        pred = model(x, m)
        loss = 0.96 * ssim_loss(pred, y) + 0.04 * torch.mean((pred - y) ** 2)
        opt.zero_grad(); loss.backward(); opt.step()
        log.append(loss.item()); step += 1
        if step % 100 == 0:
            print(f"step {step}  loss {np.mean(log[-100:]):.4f}  {time.time() - t0:.0f}s", flush=True)
        if step % a.save_every == 0:
            save()
    save()
    print("saved", a.out, "after", step, "steps")


if __name__ == "__main__":
    main()
