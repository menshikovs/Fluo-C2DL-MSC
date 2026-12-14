"""Data preparation: controlled normalisation, label policy, sampling, augmentation.

Label policy (see REPORT_V1.md):
  * Gold SEG pixels are certain foreground.
  * Gold SEG covers only a subset of the cells in a frame -> un-annotated pixels are NOT trusted background.
  * Gold TRA markers (complete over all frames) show where real cells are.
  * Silver truth is a computer-generated consensus (NOT error-free); it is used with a lower weight and
    only where corroborated by an independent gold TRA marker.
Label values: 0 background, 1 foreground, 255 ignore.
"""
from __future__ import annotations
import numpy as np
import cv2
from scipy import ndimage as ndi
from .ctc_io import load_sequence, read_tif, seg_to_track_ids

IGNORE = 255


def normalize(raw: np.ndarray) -> np.ndarray:
    """Per-frame controlled normalisation of a native uint16 frame -> float32.
    x = (raw - median) / (p99.5 - median).  Median ~ background (cells cover ~5 % of pixels).
    No clipping, no quantisation; original file is never modified. Compensates the
    strong intensity drift between frames (p99 36k -> 17k observed in seq 02)."""
    a = raw.astype(np.float32)
    bg = float(np.median(a))
    hi = float(np.percentile(a, 99.5))
    scale = max(hi - bg, 256.0)  # at least one 8-bit level of the 16-bit container
    return (a - bg) / scale


def _dilate(mask, r):
    if r <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def corroborated_components(silver: np.ndarray, markers: np.ndarray) -> np.ndarray:
    """Silver instance labels that contain at least one gold TRA marker pixel (bool mask of such pixels)."""
    keep = np.unique(silver[(markers > 0) & (silver > 0)])
    return np.isin(silver, keep[keep > 0])


def build_target(gold, silver, markers, mode: str, ring: int = 2, marker_r: int = 10):
    """Return (label uint8 {0,1,255}, weight float32) for one frame.

    gold: gold SEG labels or None; silver: silver labels or None; markers: gold TRA label image.
    mode: 'gold' -> only gold pixels are positive; silver/marker regions without gold are ignored.
          'gold+silver' -> additionally corroborated silver pixels are positive (weight 0.5) and
          silver frames without gold are used with a boundary ring ignored.
    """
    H, W = markers.shape
    label = np.zeros((H, W), np.uint8)
    weight = np.ones((H, W), np.float32)
    mk = _dilate(markers > 0, marker_r)
    sil = (silver > 0) if silver is not None else np.zeros((H, W), bool)
    if gold is not None:
        pos = gold > 0
        label[pos] = 1
        unk = (_dilate(sil, 3) | mk) & ~pos          # real/possible cells without gold mask
        label[unk] = IGNORE
        if mode == "gold+silver" and silver is not None:
            cor = corroborated_components(silver, markers) & ~pos
            label[cor] = 1
            weight[cor] = 0.5
            # boundary ring around silver-derived pixels stays ignored
            ring_px = _dilate(cor, ring) & ~_dilate(cor, 0) & ~pos
            label[ring_px & (label == 0)] = IGNORE
    else:
        if mode != "gold+silver" or silver is None:
            return None
        cor = corroborated_components(silver, markers)
        label[cor] = 1
        weight[:] = 0.5
        # silver components without a gold marker may be errors or untracked cells -> ignore
        unc = sil & ~cor
        label[(_dilate(unc, 3) | mk) & ~cor] = IGNORE
        ring_px = _dilate(cor, ring) & ~cor
        label[ring_px] = IGNORE
    return label, weight


class SeqData:
    """In-memory cache of one training sequence."""

    def __init__(self, seq: str, mode: str):
        s = load_sequence(seq)
        self.seq = seq
        self.frames = sorted(s.frames)
        self.raw = {t: read_tif(s.frames[t]) for t in self.frames}
        self.img = {t: normalize(self.raw[t]) for t in self.frames}
        gold = {t: read_tif(p) for t, p in s.gold_seg.items()}
        silver = {t: read_tif(p) for t, p in s.silver_seg.items()}
        marks = {t: read_tif(p) for t, p in s.gold_tra.items()}
        self.gold, self.silver, self.markers = gold, silver, marks
        self.targets = {}
        for t in self.frames:
            r = build_target(gold.get(t), silver.get(t), marks[t], mode)
            if r is not None:
                self.targets[t] = r
        self.inst = {}  # instance labels aligned with targets for later heads
        for t in self.targets:
            self.inst[t] = gold[t] if t in gold else silver.get(t)
        self.train_frames = sorted(self.targets)


def random_scale_rotate(img, lab, wt, rng, smin, smax):
    s = float(np.exp(rng.uniform(np.log(smin), np.log(smax))))
    ang = rng.uniform(0, 360)
    return s, ang


def make_batch(datas, crop, bs, rng, scale=(0.6, 1.7), fg_prob=0.7):
    """Sample a batch of random crops with scale/rotation/flip/intensity augmentation."""
    X = np.zeros((bs, 1, crop, crop), np.float32)
    Y = np.full((bs, crop, crop), IGNORE, np.uint8)
    Wt = np.zeros((bs, crop, crop), np.float32)
    for i in range(bs):
        d = datas[rng.integers(len(datas))]
        t = d.train_frames[rng.integers(len(d.train_frames))]
        img, (lab, wt) = d.img[t], d.targets[t]
        H, W = img.shape
        s = float(np.exp(rng.uniform(np.log(scale[0]), np.log(scale[1]))))
        ang = rng.uniform(0, 360) if rng.random() < 0.5 else 90 * rng.integers(4)
        if rng.random() < fg_prob and (lab == 1).any():
            ys, xs = np.nonzero(lab == 1)
            k = rng.integers(len(ys))
            cy, cx = float(ys[k]), float(xs[k])
            cy += rng.normal(0, crop / 6 / s); cx += rng.normal(0, crop / 6 / s)
        else:
            cy, cx = rng.uniform(0, H), rng.uniform(0, W)
        # affine mapping output crop -> source (rotation by ang, scale s about crop centre)
        M = cv2.getRotationMatrix2D((cx, cy), ang, s)
        M[0, 2] += crop / 2 - cx
        M[1, 2] += crop / 2 - cy
        flags = cv2.INTER_LINEAR
        x = cv2.warpAffine(img, M, (crop, crop), flags=flags, borderMode=cv2.BORDER_REFLECT)
        y = cv2.warpAffine(lab, M, (crop, crop), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)
        w = cv2.warpAffine(wt, M, (crop, crop), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if rng.random() < 0.5:
            x, y, w = x[:, ::-1], y[:, ::-1], w[:, ::-1]
        gain = float(np.exp(rng.uniform(np.log(0.6), np.log(1.6))))
        x = x * gain + rng.normal(0, 0.05) + rng.normal(0, 0.03, x.shape).astype(np.float32)
        X[i, 0], Y[i], Wt[i] = x, y, w
    return X, Y, Wt
