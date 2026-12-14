"""Small U-Net with optional extra heads (used by Stage-3 components)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.GELU(),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.GELU())


class UNet(nn.Module):
    def __init__(self, in_ch=1, base=24, depth=4, heads=None):
        super().__init__()
        heads = heads or {"fg": 1}
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([_block(in_ch if i == 0 else ch[i - 1], ch[i]) for i in range(depth + 1)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(depth)])
        self.dec = nn.ModuleList([_block(2 * ch[i], ch[i]) for i in range(depth)])
        self.heads = nn.ModuleDict({k: nn.Conv2d(ch[0], c, 1) for k, c in heads.items()})
        self.depth = depth

    def features(self, x):
        H, W = x.shape[-2:]
        m = 2 ** self.depth
        ph, pw = (-H) % m, (-W) % m
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips[-1]
        for i in reversed(range(self.depth)):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
        return x[..., :H, :W]

    def forward(self, x):
        f = self.features(x)
        return {k: h(f) for k, h in self.heads.items()}
