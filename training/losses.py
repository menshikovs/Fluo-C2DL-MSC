"""soft-clDice (Shit et al., CVPR 2021) with masked supervision, plus head losses of the multi-head U-Net.
Soft skeleton follows the official implementation (jocpae/clDice): iterative soft erosion/opening with min/max pooling; all maths in float32."""
from __future__ import annotations
import torch
import torch.nn.functional as F


def soft_erode(x):
    p1 = -F.max_pool2d(-x, (3, 1), 1, (1, 0)); p2 = -F.max_pool2d(-x, (1, 3), 1, (0, 1))
    return torch.min(p1, p2)


def soft_dilate(x):
    return F.max_pool2d(x, 3, 1, 1)


def soft_open(x):
    return soft_dilate(soft_erode(x))


def soft_skel(x, iters=10):
    """x: (B,1,H,W) in [0,1] -> soft skeleton in [0,1]."""
    x1 = soft_open(x); skel = F.relu(x - x1)
    for _ in range(iters):
        x = soft_erode(x); x1 = soft_open(x); delta = F.relu(x - x1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice(prob, target, valid=None, iters=10, eps=1e-6):
    """1 - clDice. prob/target: (B,H,W) in [0,1]; valid: (B,H,W) {0,1} supervision mask (unknown regions excluded).
    Predictions and targets are multiplied by the mask before skeletonisation; sums are restricted to a core region 3 px away from the mask border
    (soft erosion artefacts at ignore borders). Empty targets give zero loss for that sample."""
    p = prob.unsqueeze(1).float(); t = target.unsqueeze(1).float()
    if valid is not None:
        v = valid.unsqueeze(1).float(); p, t = p * v, t * v
        core = -F.max_pool2d(-v, 7, 1, 3)               # 1 only where a 7x7 window is fully valid
    else:
        core = torch.ones_like(p)
    sp, st = soft_skel(p, iters) * core, soft_skel(t, iters) * core
    dims = (1, 2, 3)
    tprec = ((sp * t).sum(dims) + eps) / (sp.sum(dims) + eps)
    tsens = ((st * p).sum(dims) + eps) / (st.sum(dims) + eps)
    cl = 2 * tprec * tsens / (tprec + tsens)
    has = (st.sum(dims) > 1.0).float()
    return ((1 - cl) * has).sum() / has.sum().clamp(min=1)


def _dice(p, t, w):
    return 1 - (2 * (p * t * w).sum() + 1) / ((p * w).sum() + (t * w).sum() + 1)


def make_loss(heads, lam_cl=0.0, w=dict(fg=1.0, contact=0.5, dist=0.25, skel=0.25), pos_w=5.0, log=None):
    """returns loss(o, y, wt, aux); y in {0,1,255}; aux: contact, dist, skel (B,H,W) float, 'ign_margin' (B,H,W) valid-core mask."""
    def loss(o, y, wt, aux):
        valid = (y != 255).float(); t = (y == 1).float(); wv = valid * wt
        lg = o["fg"][:, 0]
        bce = F.binary_cross_entropy_with_logits(lg, t, reduction="none"); p = torch.sigmoid(lg)
        L_fg = (bce * wv).sum() / wv.sum().clamp(min=1) + _dice(p, t, wv)
        L = w["fg"] * L_fg; parts = dict(fg=float(L_fg))
        if lam_cl > 0:
            Lc = soft_cldice(p, t, valid * (wt >= 0.99).float()); L = L + lam_cl * Lc; parts["cldice"] = float(Lc)   # Gold-certain pixels only
        core = aux["core"] if aux is not None and "core" in aux else valid
        for h in ("contact", "skel"):
            if h in heads:
                cm = aux["topo"] if (h == "skel" and "topo" in aux) else core
                tt = aux[h]; lgh = o[h][:, 0]; ww = cm * (1 + (pos_w - 1) * tt)
                b = F.binary_cross_entropy_with_logits(lgh, tt, reduction="none"); ph = torch.sigmoid(lgh)
                Lh = (b * ww).sum() / ww.sum().clamp(min=1) + _dice(ph, tt, cm)
                L = L + w[h] * Lh; parts[h] = float(Lh); parts[h + "_bce"] = float((b * ww).sum() / ww.sum().clamp(min=1)); parts[h + "_dice"] = float(_dice(ph, tt, cm))   # logging only
        if "dist" in heads:
            td = aux["dist"]; pd_ = torch.sigmoid(o["dist"][:, 0])
            Ld = (F.smooth_l1_loss(pd_, td, reduction="none", beta=0.1) * valid).sum() / valid.sum().clamp(min=1)
            L = L + w["dist"] * Ld; parts["dist"] = float(Ld)
        if log is not None: log.append(parts)
        return L
    return loss
