"""v17 configurable postprocessing pipeline on a foreground probability map.
fusion (outside) -> threshold | hysteresis -> components -> EDT (+smoothing) -> markers (+shallow-maximum suppression) -> watershed -> hole fill -> morphology merge (RAG) -> area filtering.
Default configuration reproduces cellroi_v5.recon.contact_watershed(P, None, None, min_area=60) + cellroi_v12.evalcore.floorfilter exactly (tested)."""
from __future__ import annotations
import time
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label as cc_label, regionprops
from skimage.segmentation import watershed

BASE = dict(thr=0.5, hyst=None, sigma=0.0, h=0.0, edt_frac=0.6, min_marker=100, min_area=60, merge=None, area="A0")
MERGE = {"cons": dict(neck=0.80, p=0.90, d=0.60, sol=0.90), "mod": dict(neck=0.60, p=0.80, d=0.50, sol=0.85), "cal": dict(neck=0.70, p=0.90, d=0.15, sol=0.40)}
AREA_SCALE = {"A0": 1.0, "A1": 0.75, "A2": 1.25}


def foreground(P, cfg):
    if cfg.get("hyst"):
        hi, lo = cfg["hyst"]; weak = P >= lo; lab = cc_label(weak, connectivity=2); ids = np.unique(lab[P >= hi]); ids = ids[ids > 0]
        return np.isin(lab, ids) if len(ids) else np.zeros(P.shape, bool)
    return P > cfg["thr"]


def edt_norm(m, cc, sigma=0.0):
    e = ndi.distance_transform_edt(m).astype(np.float32)
    if sigma > 0:
        den = ndi.gaussian_filter(m.astype(np.float32), sigma); e = np.where(m, ndi.gaussian_filter(e * m, sigma) / np.maximum(den, 1e-6), 0).astype(np.float32)
    d = np.zeros_like(e)
    for r in range(1, cc.max() + 1):
        c = cc == r; d[c] = e[c] / max(e[c].max(), 1e-6)
    return d, e


def make_markers(m, cc, d, e, cfg):
    core = m & (d > cfg["edt_frac"]); markers = cc_label(ndi.binary_opening(core, iterations=1), connectivity=1)
    keep = [i for i in range(1, markers.max() + 1) if (markers == i).sum() >= cfg["min_marker"]]
    mk = np.zeros(m.shape, np.int32)
    for k, i in enumerate(keep, 1): mk[markers == i] = k
    n = len(keep)
    for r in range(1, cc.max() + 1):
        c = cc == r
        if c.sum() >= cfg["min_area"] and not (mk[c] > 0).any():
            ee = ndi.distance_transform_edt(c); n += 1; mk[c & (ee >= 0.8 * ee.max())] = n
    n_before = n
    if cfg["h"] > 0 and n > 1:                                   # suppression of shallow maxima (merge markers lying in one h-dome)
        peaks = {i: float(d[mk == i].max()) for i in range(1, n + 1)}; par = {i: i for i in peaks}
        def find(i):
            while par[i] != i: par[i] = par[par[i]]; i = par[i]
            return i
        for i in sorted(peaks, key=lambda k: -peaks[k]):
            cm = cc[mk == i][0]; comp = cc == cm; reg = cc_label((d >= peaks[i] - cfg["h"]) & comp, connectivity=1); ys, xs = np.nonzero(mk == i); li = reg[ys[np.argmax(d[ys, xs])], xs[np.argmax(d[ys, xs])]]
            if li == 0: continue
            for j in peaks:
                if j != i and peaks[j] <= peaks[i] and (reg[mk == j] == li).any(): par[find(j)] = find(i)
        new = np.zeros_like(mk)
        for i in peaks: new[mk == i] = find(i)
        mk = new
    return mk, n_before


def ws_instances(m, cfg):
    """returns labels (hole-filled watershed regions, area >= min_area) and a dict with intermediate stage images"""
    if not m.any(): return np.zeros(m.shape, np.int32), dict(cc=np.zeros(m.shape, np.int32), mk=np.zeros(m.shape, np.int32), d=np.zeros(m.shape, np.float32), n_markers=0)
    cc = cc_label(m, connectivity=2); d, e = edt_norm(m, cc, cfg["sigma"]); mk, nb = make_markers(m, cc, d, e, cfg); ws = watershed(-d, mk, mask=m); out = np.zeros(m.shape, np.int32); k = 0
    for l in np.unique(ws)[1:]:
        comp = ndi.binary_fill_holes(ws == l)
        if comp.sum() >= cfg["min_area"]: k += 1; out[comp & (out == 0)] = k
    return out, dict(cc=cc, mk=mk, d=d, n_markers=int(len(np.unique(mk)) - 1))


def _pairs(lab):
    a1, b1 = lab[:, :-1], lab[:, 1:]; a2, b2 = lab[:-1], lab[1:]; out = {}
    for a, b, ys, xs in ((a1, b1, None, 1), (a2, b2, 1, None)):
        sel = (a > 0) & (b > 0) & (a != b); yy, xx = np.nonzero(sel)
        for y, x in zip(yy, xx):
            y2, x2 = (y, x + 1) if xs else (y + 1, x); key = (min(a[y, x], b[y, x]), max(a[y, x], b[y, x])); out.setdefault(key, []).append((y, x, y2, x2))
    return out


def merge_instances(lab, P, d, rule):
    """greedy merge of adjacent watershed instances of one foreground component by the conservative / moderate rule (all four conditions)"""
    lab = lab.copy(); n_merged = 0; maxe = {}
    def me(l):
        if l not in maxe:
            ys, xs = np.nonzero(lab == l); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; c = np.pad(lab[y0:y1, x0:x1] == l, 1); maxe[l] = float(ndi.distance_transform_edt(c).max())
        return maxe[l]
    while True:
        best = None
        for (a, b), pts in _pairs(lab).items():
            pts = np.array(pts); L = len(pts); neck = L / (2 * max(min(me(a), me(b)), 1.0)); bp = float(np.mean(np.r_[P[pts[:, 0], pts[:, 1]], P[pts[:, 2], pts[:, 3]]])); bd = float(np.mean(np.r_[d[pts[:, 0], pts[:, 1]], d[pts[:, 2], pts[:, 3]]]))
            if neck < rule["neck"] or bp < rule["p"] or bd < rule["d"]: continue
            u = (lab == a) | (lab == b); ys, xs = np.nonzero(u); crop = u[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; rp = regionprops(crop.astype(np.uint8))[0]
            if rp.solidity < rule["sol"]: continue
            if best is None or neck > best[0]: best = (neck, a, b)
        if best is None: break
        _, a, b = best; lab[lab == b] = a; maxe.pop(a, None); maxe.pop(b, None); n_merged += 1
    out = np.zeros_like(lab); k = 0
    for l in np.unique(lab)[1:]: k += 1; out[lab == l] = k
    return out, n_merged


def area_filter(lab, P, floor, mode="A0"):
    out = np.zeros_like(lab); k = 0; H, W = lab.shape; removed = []
    for l in np.unique(lab)[1:]:
        m = lab == l; ys, xs = np.nonzero(m); border = ys.min() == 0 or xs.min() == 0 or ys.max() == H - 1 or xs.max() == W - 1; a = m.sum()
        fe = (floor / 3 if border else floor) * (AREA_SCALE.get(mode, 1.0)); ok = a >= fe
        if mode == "A3" and not ok: ok = a >= 0.5 * fe and float(P[m].mean()) >= 0.90
        if ok: k += 1; out[m] = k
        else: removed.append(int(l))
    return out, removed


def run(P, cfg, floor, stages=False):
    """full pipeline for one frame; returns final labels (and stage dict if requested)"""
    c = {**BASE, **cfg}; tm = {}; t0 = time.perf_counter(); m = foreground(P, c); tm["fg"] = time.perf_counter() - t0
    t0 = time.perf_counter(); lab, info = ws_instances(m, c); tm["ws"] = time.perf_counter() - t0; n_merge = 0; lab_ws = lab
    if c["merge"]:
        t0 = time.perf_counter(); lab, n_merge = merge_instances(lab, P, info["d"], MERGE[c["merge"]]); tm["merge"] = time.perf_counter() - t0
    t0 = time.perf_counter(); out, removed = area_filter(lab, P, floor, c["area"]); tm["area"] = time.perf_counter() - t0
    if stages: return out, dict(mask=m, lab_ws=lab_ws, lab_merged=lab, removed=removed, n_merged=n_merge, timing=tm, **info)
    return out


def fuse(p_tile, p_full, w_tile):
    assert p_tile.shape == p_full.shape
    return (w_tile * p_tile + (1.0 - w_tile) * p_full).astype(np.float32)
