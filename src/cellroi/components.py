"""Stage-3 components (each switchable): CenterPoint heat-map, boundary target + boundary-aware loss,
multi-head batches carrying instance labels."""
from __future__ import annotations
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from .data import SeqData, IGNORE, _dilate


class SeqDataMulti(SeqData):
    """SeqData + instance label image per training frame (gold instances, plus corroborated silver-only
    instances in gold+silver mode)."""

    def __init__(self, seq, mode):
        super().__init__(seq, mode)
        self.inst_full = {}
        for t in self.train_frames:
            g = self.gold.get(t)
            s = self.silver.get(t)
            if g is not None:
                inst = g.astype(np.uint16).copy()
                if mode == "gold+silver" and s is not None:
                    nxt = int(inst.max()) + 1
                    for l in np.unique(s)[1:]:
                        m = s == l
                        if (inst[m] > 0).mean() < 0.3 and self.targets[t][0][m].mean() > 0.5:   # labelled 1 by silver
                            inst[m & (inst == 0)] = nxt; nxt += 1
            else:
                inst = s.astype(np.uint16)
            self.inst_full[t] = inst


def center_heat(inst: np.ndarray, sigma_min=4.0, sigma_frac=0.08):
    """One Gaussian per instance centred on the pole of inaccessibility (EDT maximum, always inside the
    cell - the centroid of the irregular, low-solidity cells often lies outside). Peak value 1."""
    heat = np.zeros(inst.shape, np.float32)
    H, W = inst.shape
    yy, xx = None, None
    for l in np.unique(inst)[1:]:
        m = inst == l
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        sub = np.pad(m[y0:y1, x0:x1], 1)
        d = ndi.distance_transform_edt(sub)[1:-1, 1:-1]
        cy, cx = np.unravel_index(np.argmax(d), d.shape)
        cy += y0; cx += x0
        sig = max(sigma_min, sigma_frac * np.sqrt(m.sum()))
        r = int(3 * sig)
        ya, yb, xa, xb = max(0, cy - r), min(H, cy + r + 1), max(0, cx - r), min(W, cx + r + 1)
        gy, gx = np.mgrid[ya:yb, xa:xb]
        g = np.exp(-((gy - cy) ** 2 + (gx - cx) ** 2) / (2 * sig ** 2)).astype(np.float32)
        heat[ya:yb, xa:xb] = np.maximum(heat[ya:yb, xa:xb], g)
    return heat


def boundary_map(inst: np.ndarray, width=2):
    """Instance boundary band: inner boundary of every instance (separates touching cells), thickened."""
    b = np.zeros(inst.shape, bool)
    for l in np.unique(inst)[1:]:
        m = (inst == l).astype(np.uint8)
        b |= (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0
    return _dilate(b, width - 1) if width > 1 else b


def make_batch_multi(datas, crop, bs, rng, scale=(0.6, 1.7), fg_prob=0.7, want=("ctr", "bnd")):
    """Like data.make_batch but also warps instance labels and derives centre / boundary targets."""
    X = np.zeros((bs, 1, crop, crop), np.float32)
    Y = np.full((bs, crop, crop), IGNORE, np.uint8)
    Wt = np.zeros((bs, crop, crop), np.float32)
    aux = {k: np.zeros((bs, crop, crop), np.float32) for k in want}
    for i in range(bs):
        d = datas[rng.integers(len(datas))]
        t = d.train_frames[rng.integers(len(d.train_frames))]
        img, (lab, wt), inst = d.img[t], d.targets[t], d.inst_full[t]
        H, W = img.shape
        s = float(np.exp(rng.uniform(np.log(scale[0]), np.log(scale[1]))))
        ang = rng.uniform(0, 360) if rng.random() < 0.5 else 90 * rng.integers(4)
        if rng.random() < fg_prob and (lab == 1).any():
            ys, xs = np.nonzero(lab == 1)
            k = rng.integers(len(ys))
            cy = float(ys[k]) + rng.normal(0, crop / 6 / s); cx = float(xs[k]) + rng.normal(0, crop / 6 / s)
        else:
            cy, cx = rng.uniform(0, H), rng.uniform(0, W)
        M = cv2.getRotationMatrix2D((cx, cy), ang, s)
        M[0, 2] += crop / 2 - cx; M[1, 2] += crop / 2 - cy
        x = cv2.warpAffine(img, M, (crop, crop), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        y = cv2.warpAffine(lab, M, (crop, crop), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)
        w = cv2.warpAffine(wt, M, (crop, crop), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ins = cv2.warpAffine(inst, M, (crop, crop), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        flip = rng.random() < 0.5
        if flip:
            x, y, w, ins = x[:, ::-1], y[:, ::-1], w[:, ::-1], ins[:, ::-1]
        # heat of cells cut by the crop border would peak at the border -> compute on the full warped instance
        if "ctr" in want:
            aux["ctr"][i] = center_heat(np.ascontiguousarray(ins))
        if "bnd" in want:
            aux["bnd"][i] = boundary_map(np.ascontiguousarray(ins))
        gain = float(np.exp(rng.uniform(np.log(0.6), np.log(1.6))))
        x = x * gain + rng.normal(0, 0.05) + rng.normal(0, 0.03, x.shape).astype(np.float32)
        X[i, 0], Y[i], Wt[i] = x, y, w
    return X, Y, Wt, aux


def multi_loss(heads=("fg", "ctr", "bnd"), bnd_weight=3.0, w_ctr=2.0, w_bnd=1.0, boundary_aware=True):
    """Masked losses. fg: BCE+Dice (optionally boundary-weighted); ctr: weighted BCE on Gaussian target;
    bnd: weighted BCE + Dice on the boundary band. Ignore (255) pixels never contribute."""
    def loss(o, y, w, aux):
        valid = (y != IGNORE).float()
        t = (y == 1).float()
        wv = valid * w
        if boundary_aware and "bnd" in aux:
            wv_fg = wv * (1 + bnd_weight * aux["bnd"])
        else:
            wv_fg = wv
        lg = o["fg"][:, 0]
        bce = F.binary_cross_entropy_with_logits(lg, t, reduction="none")
        L = (bce * wv_fg).sum() / wv_fg.sum().clamp(min=1)
        p = torch.sigmoid(lg)
        L = L + 1 - (2 * (p * t * wv_fg).sum() + 1) / ((p * wv_fg).sum() + (t * wv_fg).sum() + 1)
        if "ctr" in heads:
            tc = aux["ctr"]
            bc = F.binary_cross_entropy_with_logits(o["ctr"][:, 0], tc, reduction="none")
            wc = wv * (1 + 10 * tc)
            L = L + w_ctr * (bc * wc).sum() / wc.sum().clamp(min=1)
        if "bnd" in heads:
            tb = aux["bnd"]
            bb = F.binary_cross_entropy_with_logits(o["bnd"][:, 0], tb, reduction="none")
            wb = wv * (1 + 4 * tb)
            pb = torch.sigmoid(o["bnd"][:, 0])
            L = L + w_bnd * ((bb * wb).sum() / wb.sum().clamp(min=1) + 1 - (2 * (pb * tb * wv).sum() + 1) / ((pb * wv).sum() + (tb * wv).sum() + 1))
        return L
    return loss
