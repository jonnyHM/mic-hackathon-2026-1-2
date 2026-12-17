"""Partial-convolution U-Net for inpainting (comparison model, after Ayar et al., Small Methods 2025,
which uses a partial-convolution U-Net on 256x256 SICM images with loss 0.96*(1-SSIM) + 0.04*MSE).
Their code is not released; this is our re-implementation, smaller (default channels 16..128 in scripts/train_unet.py, theirs 64..512)
so that it trains on a laptop CPU. Partial convolution: Liu et al. 2018, arXiv:1804.07723.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PConv(nn.Module):
    """Convolution over valid pixels only, renormalised by the number of valid inputs; returns the updated mask."""

    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding=k // 2)
        self.register_buffer("ones", torch.ones(1, 1, k, k))
        self.k = k

    def forward(self, x, m):  # m: (B,1,H,W), 1 = valid
        with torch.no_grad():
            cnt = F.conv2d(m, self.ones, padding=self.k // 2)
            new_m = (cnt > 0).float()
            ratio = (self.k * self.k) / cnt.clamp(min=1.0) * new_m
        out = self.conv(x * m)
        b = self.conv.bias.view(1, -1, 1, 1)
        out = ((out - b) * ratio + b) * new_m
        return out, new_m


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1, self.c2 = PConv(cin, cout), PConv(cout, cout)

    def forward(self, x, m):
        x, m = self.c1(x, m)
        x = F.relu(x)
        x, m = self.c2(x, m)
        return F.relu(x), m


class PartialUNet(nn.Module):
    def __init__(self, ch=(32, 64, 128, 256), dropout=0.2):
        super().__init__()
        self.enc = nn.ModuleList()
        cin = 1
        for c in ch:
            self.enc.append(Block(cin, c))
            cin = c
        self.mid = Block(ch[-1], ch[-1])
        self.drop = nn.Dropout2d(dropout)
        self.dec = nn.ModuleList(Block(ch[i] + (ch[i + 1] if i + 1 < len(ch) else ch[-1]), ch[i])
                                 for i in reversed(range(len(ch))))
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x, m):
        skips = []
        for blk in self.enc:
            x, m = blk(x, m)
            skips.append((x, m))
            x, m = F.max_pool2d(x, 2), F.max_pool2d(m, 2)
        x, m = self.mid(self.drop(x), m)
        for blk, (sx, sm) in zip(self.dec, reversed(skips)):
            x = F.interpolate(x, size=sx.shape[-2:], mode="nearest")
            m = F.interpolate(m, size=sx.shape[-2:], mode="nearest")
            x, m = blk(torch.cat([x, sx], 1), torch.maximum(m, sm))
        return self.out(x)


def ssim_loss(a, b, win=11, sigma=1.5):
    g = torch.exp(-((torch.arange(win) - win // 2) ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).to(a)
    w = (g[:, None] * g[None, :])[None, None]
    mu_a, mu_b = F.conv2d(a, w), F.conv2d(b, w)
    saa = F.conv2d(a * a, w) - mu_a ** 2
    sbb = F.conv2d(b * b, w) - mu_b ** 2
    sab = F.conv2d(a * b, w) - mu_a * mu_b
    L = 4.0  # inputs are standardised; dynamic range of roughly +-2
    c1, c2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return 1 - s.mean()


def standardise(img, valid):
    mu, sd = float(img[valid].mean()), float(img[valid].std()) + 1e-6
    return (img - mu) / sd, mu, sd


@torch.no_grad()
def unet_fill(model, image, mask, prev=None):
    """Inpaint one image (H, W) with mask True = missing. Measured pixels returned unchanged.
    Pads to a multiple of 16 by reflection. Returns (recon, None)."""
    model.eval()
    valid = ~mask
    z, mu, sd = standardise(np.where(mask, 0, image), valid)
    H, W = z.shape
    ph, pw = (-H) % 16, (-W) % 16
    zp = np.pad(np.where(mask, 0, z), ((0, ph), (0, pw)), mode="reflect")
    vp = np.pad(valid.astype(np.float32), ((0, ph), (0, pw)), mode="reflect")
    x = torch.from_numpy(zp).float()[None, None]
    m = torch.from_numpy(vp).float()[None, None]
    y = model(x, m)[0, 0, :H, :W].numpy() * sd + mu
    return np.where(mask, y, image), None


def load_unet(path):
    ck = torch.load(path, map_location="cpu")
    model = PartialUNet(ch=tuple(ck.get("channels", (32, 64, 128, 256))))
    model.load_state_dict(ck["state_dict"])
    return model.eval()
