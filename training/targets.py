"""Contact / distance / skeleton targets from INSTANCE images (per instance, never from the merged foreground), and the batch sampler (targets recomputed after augmentation)."""
from __future__ import annotations
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
import sys
from pathlib import Path
from cellroi.data import IGNORE  # noqa: E402

CONTACT_D = 3


def contact_map(ins, d=CONTACT_D):
    """pixels of instance i that lie within d px of a DIFFERENT instance j (both >0). Cell-to-background borders are not contact."""
    out = np.zeros(ins.shape, bool); ids = [int(i) for i in np.unique(ins)[1:]]
    if len(ids) < 2: return out
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
    for i in ids:
        mi = (ins == i).astype(np.uint8)
        other = (ins > 0) & (ins != i)
        out |= (mi > 0) & (cv2.dilate(other.astype(np.uint8), k) > 0)
    return out


def distance_map(ins):
    """per-instance EDT normalised by that instance's own maximum (0..1); 0 outside instances"""
    out = np.zeros(ins.shape, np.float32)
    for l in np.unique(ins)[1:]:
        m = ins == l; ys, xs = np.nonzero(m); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        sub = np.pad(m[y0:y1, x0:x1], 1); d = ndi.distance_transform_edt(sub)[1:-1, 1:-1]
        out[y0:y1, x0:x1][m[y0:y1, x0:x1]] = (d / max(d.max(), 1e-6))[m[y0:y1, x0:x1]]
    return out


def skeleton_map(ins, width=3):
    """per-instance morphological skeleton (never from the merged foreground), dilated to `width` px"""
    out = np.zeros(ins.shape, bool)
    for l in np.unique(ins)[1:]:
        m = ins == l
        if m.sum() < 20: continue
        out |= skeletonize(m)
    return cv2.dilate(out.astype(np.uint8), np.ones((width, width), np.uint8)) > 0 if width > 1 else out


def valid_core(y, margin=3):
    """1 where the pixel is supervised and farther than `margin` px from any ignore pixel (targets near unknown regions are unreliable)"""
    ign = (y == IGNORE).astype(np.uint8)
    return ((cv2.dilate(ign, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)) == 0)).astype(np.float32)


def make_batch_v5(datas, crop, bs, rng, want, scale=(0.6, 1.7), fg_prob=0.7, contact_prob=0.0):
    """like cellroi.components.make_batch_multi, targets derived AFTER warping from the warped instance image."""
    X = np.zeros((bs, 1, crop, crop), np.float32); Y = np.full((bs, crop, crop), IGNORE, np.uint8); Wt = np.zeros((bs, crop, crop), np.float32)
    aux = {k: np.zeros((bs, crop, crop), np.float32) for k in list(want) + ["core", "topo"]}
    for i in range(bs):
        d = datas[rng.integers(len(datas))]; t = d.train_frames[rng.integers(len(d.train_frames))]
        img, (lab, wt), inst = d.img[t], d.targets[t], d.inst_full[t]; H, W = img.shape
        s = float(np.exp(rng.uniform(np.log(scale[0]), np.log(scale[1])))); ang = rng.uniform(0, 360) if rng.random() < 0.5 else 90 * rng.integers(4)
        cp_ = None
        if contact_prob > 0:                                              # amendment A1: oversample crops centred on contact pixels (they occupy 3-9 % of random crops)
            if not hasattr(d, "_cpix"): d._cpix = {}
            if t not in d._cpix: d._cpix[t] = np.nonzero(contact_map(inst.astype(np.int32)))
            if len(d._cpix[t][0]) and rng.random() < contact_prob: cp_ = d._cpix[t]
        if cp_ is not None:
            k = rng.integers(len(cp_[0])); cy = float(cp_[0][k]) + rng.normal(0, crop / 8 / s); cx = float(cp_[1][k]) + rng.normal(0, crop / 8 / s)
        elif rng.random() < fg_prob and (lab == 1).any():
            ys, xs = np.nonzero(lab == 1); k = rng.integers(len(ys)); cy = float(ys[k]) + rng.normal(0, crop / 6 / s); cx = float(xs[k]) + rng.normal(0, crop / 6 / s)
        else:
            cy, cx = rng.uniform(0, H), rng.uniform(0, W)
        M = cv2.getRotationMatrix2D((cx, cy), ang, s); M[0, 2] += crop / 2 - cx; M[1, 2] += crop / 2 - cy
        x = cv2.warpAffine(img, M, (crop, crop), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        y = cv2.warpAffine(lab, M, (crop, crop), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)
        w = cv2.warpAffine(wt, M, (crop, crop), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ins = cv2.warpAffine(inst, M, (crop, crop), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if rng.random() < 0.5: x, y, w, ins = x[:, ::-1], y[:, ::-1], w[:, ::-1], ins[:, ::-1]
        ins = np.ascontiguousarray(ins); y = np.ascontiguousarray(y)
        # instances that lie in unsupervised (IGNORE) pixels are unknown: remove them before building targets
        ins = np.where(y == IGNORE, 0, ins)
        if "contact" in want: aux["contact"][i] = contact_map(ins)
        if "dist" in want: aux["dist"][i] = distance_map(ins)
        gold_px = (np.ascontiguousarray(w) >= 0.99)                      # Gold (weight 1) and known background; Silver-derived pixels have weight 0.5 (audit: Silver loses ~35 % of thin pixels)
        if "skel" in want: aux["skel"][i] = skeleton_map(np.where(gold_px, ins, 0))
        aux["core"][i] = valid_core(y)
        aux["topo"][i] = valid_core(np.where(gold_px, y, IGNORE).astype(np.uint8))   # topology supervision only where Gold is certain
        gain = float(np.exp(rng.uniform(np.log(0.6), np.log(1.6)))); x = x * gain + rng.normal(0, 0.05) + rng.normal(0, 0.03, x.shape).astype(np.float32)
        X[i, 0], Y[i], Wt[i] = x, y, w
    return X, Y, Wt, aux
