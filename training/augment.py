"""v6 classical augmentation (protocol V6): deterministic manifest of allowed transforms + online generation of patches.
Allowed: original, V/H flip, isotropic scaling 0.9-1.1, rotation -180..180, brightness +-10/255, contrast 0.9-1.1, gamma 0.9-1.1, Gaussian noise sigma 0.01-0.03,
defocus (disk radius 1-2 px), Gaussian blur (3x3 kernel, sigma 0.5-1.0). Nothing else. Photometric transforms act on the already NORMALISED patch (units: [0,1] <-> 0..255 levels),
geometry is ONE affine warp (images bilinear, labels/weights/instances nearest, image padding reflected but every padded label is IGNORE); targets are rebuilt from the warped instances."""
from __future__ import annotations
import sys
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import find_objects as ndi_find_objects
from cellroi.data import IGNORE  # noqa: E402
from targets import contact_map, distance_map, skeleton_map, valid_core  # noqa: E402

RANGES = dict(scale=(0.9, 1.1), angle=(-180.0, 180.0), bright=(-10.0, 10.0), contrast=(0.9, 1.1), gamma=(0.9, 1.1), noise=(0.01, 0.03), defocus=(1.0, 2.0), blur_sigma=(0.5, 1.0))
COUNTS = dict(orig=1, vflip=1, hflip=1, scale=10, rot=10, bright=10, contrast=10, gamma=10, noise=10, defocus=5, blur=6)   # 74 effective variants per frame
POLICY_KINDS = {"A1": ["orig", "vflip", "hflip"], "A2": ["orig", "vflip", "hflip", "scale", "rot"], "A3": ["orig", "vflip", "hflip", "scale", "rot", "bright", "contrast", "gamma"],
                "A4": list(COUNTS)}


def _strat(lo, hi, n, drop_zero=False):
    v = np.linspace(lo, hi, n)
    return v


def _entry(frame, **kw):
    e = dict(frame=frame, vflip=False, hflip=False, scale=1.0, angle=0.0, bright=0.0, contrast=1.0, gamma=1.0, noise=0.0, blur=None, kind="orig"); e.update(kw); return e


def variants_for_kind(kind, frame):
    """deterministic parameter list of one transform kind (no randomness except the noise realisation, which comes from the training RNG)"""
    if kind == "orig": return [_entry(frame, kind=kind)]
    if kind == "vflip": return [_entry(frame, kind=kind, vflip=True)]
    if kind == "hflip": return [_entry(frame, kind=kind, hflip=True)]
    if kind == "scale": return [_entry(frame, kind=kind, scale=float(s)) for s in np.linspace(*RANGES["scale"], COUNTS["scale"])]
    if kind == "rot": return [_entry(frame, kind=kind, angle=float(-180 + 36 * (k + 0.5))) for k in range(COUNTS["rot"])]
    if kind == "bright": return [_entry(frame, kind=kind, bright=float(b)) for b in np.linspace(*RANGES["bright"], COUNTS["bright"])]
    if kind == "contrast": return [_entry(frame, kind=kind, contrast=float(c)) for c in np.linspace(*RANGES["contrast"], COUNTS["contrast"])]
    if kind == "gamma": return [_entry(frame, kind=kind, gamma=float(g)) for g in np.linspace(*RANGES["gamma"], COUNTS["gamma"])]
    if kind == "noise": return [_entry(frame, kind=kind, noise=float(s)) for s in np.linspace(*RANGES["noise"], COUNTS["noise"])]
    if kind == "defocus": return [_entry(frame, kind=kind, blur=("defocus", float(r))) for r in np.linspace(*RANGES["defocus"], COUNTS["defocus"])]
    if kind == "blur": return [_entry(frame, kind=kind, blur=("gauss", float(s))) for s in np.linspace(*RANGES["blur_sigma"], COUNTS["blur"])]
    raise ValueError(kind)


def combo_entries(frame, rng, n=74):
    """A5: moderate combinations. <=1 joint geometric transform (any subset of flip/scale/rotation), <=2 photometric from {bright, contrast, gamma, noise}, <=1 blur (defocus XOR gaussian);
    when >=2 photometric transforms are combined the outer 15 % of each range is excluded."""
    out = []
    for _ in range(n):
        e = _entry(frame, kind="combo")
        if rng.random() < 0.8:
            if rng.random() < 0.5: e["vflip"] = bool(rng.random() < 0.5); e["hflip"] = bool(rng.random() < 0.5)
            if rng.random() < 0.6: e["scale"] = float(rng.uniform(*RANGES["scale"]))
            if rng.random() < 0.6: e["angle"] = float(rng.uniform(*RANGES["angle"]))
        ph = list(rng.choice(["bright", "contrast", "gamma", "noise"], size=int(rng.integers(0, 3)), replace=False))
        shrink = 0.15 if len(ph) >= 2 else 0.0
        def draw(lo, hi): return float(rng.uniform(lo + shrink * (hi - lo), hi - shrink * (hi - lo)))
        for p in ph: e[p] = draw(*RANGES[p])
        r = rng.random()
        if r < 0.25: e["blur"] = ("defocus", draw(*RANGES["defocus"]))
        elif r < 0.5: e["blur"] = ("gauss", draw(*RANGES["blur_sigma"]))
        out.append(e)
    return out


def build_manifest(train_frames, policy, seed=20261128):
    """list of entries for every training frame (policy A1..A5)"""
    out = []
    for t in train_frames:
        if policy == "A5": out += combo_entries(t, np.random.default_rng([seed, int(t)]))
        else:
            for k in POLICY_KINDS[policy]: out += variants_for_kind(k, t)
    return out


def affine(entry, cx, cy, crop):
    """one affine map: rotation entry['angle'] and scale entry['scale'] about (cx, cy), recentred into a crop x crop output"""
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), entry["angle"], entry["scale"]); M[0, 2] += crop / 2 - cx; M[1, 2] += crop / 2 - cy; return M


def disk_kernel(r):
    k = int(np.ceil(r)) * 2 + 1; c = k // 2; yy, xx = np.mgrid[:k, :k]; d = np.hypot(yy - c, xx - c)
    w = np.clip(r + 0.5 - d, 0, 1).astype(np.float32); return w / w.sum()


def warp_labels_smooth(inst, M, size):
    """Instance image -> warped instance image. Each instance is warped as a float mask with BILINEAR interpolation (no padding), thresholded at 0.5 and assigned by arg-max;
    nearest-neighbour warping breaks 1-2 px processes at oblique angles and creates staircase boundaries (found by the v6 QC). Ids are preserved, no intermediate ids appear.
    Speed: only instances whose bounding box can reach the output are warped, and only inside their bounding box (identical result to a full-frame warp)."""
    w, h = size; ids = [int(i) for i in np.unique(inst)[1:]]
    out = np.zeros((h, w), np.int32)
    if not ids: return out
    best = np.zeros((h, w), np.float32); M = np.asarray(M, np.float64)
    objs = ndi_find_objects(inst)
    for l in ids:
        sl = objs[l - 1] if l - 1 < len(objs) else None
        if sl is None: continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        corners = np.array([[x0 - 1, y0 - 1, 1], [x1, y0 - 1, 1], [x0 - 1, y1, 1], [x1, y1, 1]], np.float64); q = corners @ M.T
        if q[:, 0].max() < -2 or q[:, 0].min() > w + 2 or q[:, 1].max() < -2 or q[:, 1].min() > h + 2: continue        # cannot reach the output
        m = (inst[y0:y1, x0:x1] == l).astype(np.float32); Ms = M.copy(); Ms[:, 2] = M[:, 2] + M[:, :2] @ np.array([x0, y0], np.float64)
        v = cv2.warpAffine(m, Ms, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        upd = (v > 0.5) & (v > best); out[upd] = l; best[upd] = v[upd]
    return out


def photometric(x, entry, rng, lo, hi):
    """x: float32 normalised patch; lo/hi: min/max of the SOURCE frame (controlled clipping range). Order: brightness, contrast, gamma, blur/defocus, noise."""
    x = x.astype(np.float32)
    if entry["bright"] != 0: x = np.clip(x + entry["bright"] / 255.0, lo, hi)
    if entry["contrast"] != 1.0: mu = float(x.mean()); x = np.clip(mu + entry["contrast"] * (x - mu), lo, hi)
    if entry["gamma"] != 1.0: x = np.where(x > 0, np.power(np.maximum(x, 0), entry["gamma"]), x).astype(np.float32)
    if entry["blur"] is not None:
        kind, v = entry["blur"]
        x = cv2.filter2D(x, -1, disk_kernel(v), borderType=cv2.BORDER_REFLECT) if kind == "defocus" else cv2.GaussianBlur(x, (3, 3), sigmaX=v, borderType=cv2.BORDER_REFLECT)
    if entry["noise"] > 0: x = np.clip(x + rng.normal(0, entry["noise"], x.shape).astype(np.float32), lo, hi)
    return x


def make_batch_v6(d, manifest, crop, bs, rng, want, fg_prob=0.7, contact_prob=0.0):
    """d: SeqDataMulti of the TRAIN sequence; manifest: list of entries (build_manifest). Same outputs as cellroi_v5.targets.make_batch_v5."""
    X = np.zeros((bs, 1, crop, crop), np.float32); Y = np.full((bs, crop, crop), IGNORE, np.uint8); Wt = np.zeros((bs, crop, crop), np.float32)
    aux = {k: np.zeros((bs, crop, crop), np.float32) for k in list(want) + ["core", "topo"]}
    for i in range(bs):
        e = manifest[rng.integers(len(manifest))]; t = e["frame"]
        img, (lab, wt), inst = d.img[t], d.targets[t], d.inst_full[t]; H, W = img.shape; s = e["scale"]
        cp_ = None
        if contact_prob > 0:
            if not hasattr(d, "_cpix"): d._cpix = {}
            if t not in d._cpix: d._cpix[t] = np.nonzero(contact_map(inst.astype(np.int32)))
            if len(d._cpix[t][0]) and rng.random() < contact_prob: cp_ = d._cpix[t]
        if cp_ is not None:
            k = rng.integers(len(cp_[0])); cy = float(cp_[0][k]) + rng.normal(0, crop / 8 / s); cx = float(cp_[1][k]) + rng.normal(0, crop / 8 / s)
        elif rng.random() < fg_prob and (lab == 1).any():
            ys, xs = np.nonzero(lab == 1); k = rng.integers(len(ys)); cy = float(ys[k]) + rng.normal(0, crop / 6 / s); cx = float(xs[k]) + rng.normal(0, crop / 6 / s)
        else:
            cy, cx = rng.uniform(0, H), rng.uniform(0, W)
        M = affine(e, cx, cy, crop)
        x = cv2.warpAffine(img, M, (crop, crop), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        y = cv2.warpAffine(lab, M, (crop, crop), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)
        w = cv2.warpAffine(wt, M, (crop, crop), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ins = warp_labels_smooth(inst, M, (crop, crop))
        y = np.where(y == IGNORE, IGNORE, (ins > 0).astype(np.uint8)).astype(np.uint8)      # unknown stays unknown; foreground label derived from the smoothly warped instances (consistent with all targets)
        if e["vflip"]: x, y, w, ins = x[::-1], y[::-1], w[::-1], ins[::-1]
        if e["hflip"]: x, y, w, ins = x[:, ::-1], y[:, ::-1], w[:, ::-1], ins[:, ::-1]
        prng = np.random.default_rng(int(rng.integers(2 ** 31)))      # separate stream: photometric draws never shift the geometry/sampling stream
        x = photometric(np.ascontiguousarray(x), e, prng, float(img.min()), float(img.max()))
        ins = np.ascontiguousarray(ins); y = np.ascontiguousarray(y); w = np.ascontiguousarray(w)
        ins = np.where(y == IGNORE, 0, ins)
        if "contact" in want: aux["contact"][i] = contact_map(ins)
        if "dist" in want: aux["dist"][i] = distance_map(ins)
        gold_px = w >= 0.99
        if "skel" in want: aux["skel"][i] = skeleton_map(np.where(gold_px, ins, 0))
        aux["core"][i] = valid_core(y); aux["topo"][i] = valid_core(np.where(gold_px, y, IGNORE).astype(np.uint8))
        X[i, 0], Y[i], Wt[i] = x, y, w
    return X, Y, Wt, aux
