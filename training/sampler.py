"""v7 sampler: variable square patches or FULL FRAME (non-square), policies O (old v5 ranges, same code path) and N (v6 manifest, all allowed transforms), optional QC guard,
cell-aware crop centres (E0/E1/E2) and three target modes. No resizing of the image is ever done; padded/outside-source pixels are IGNORE (never background supervision).
targets modes: "crop"        targets from the instances visible in the crop (v6 behaviour);
               "crop_masked" same, but distance/skeleton losses ignore instances that touch the crop border (their normalisation/skeleton ends are artificial);
               "canvas"      targets from the full warped instances on a larger canvas, then cropped (true distance normalisation, true skeleton, true contacts)."""
from __future__ import annotations
import sys
from pathlib import Path
import cv2
import numpy as np
from cellroi.data import IGNORE  # noqa: E402
from targets import contact_map, distance_map, skeleton_map, valid_core  # noqa: E402
import augment as A  # noqa: E402

MARGIN = 96


def affine_hw(entry, cx, cy, out_w, out_h, shift=0):
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), entry["angle"], entry["scale"]); M[0, 2] += out_w / 2 - cx + shift; M[1, 2] += out_h / 2 - cy + shift; return M


def old_entry(rng, frame):
    """policy O: the v5 ranges (scale 0.6-1.7 log-uniform, rotation uniform or multiples of 90 deg, horizontal flip 50 %, gain 0.6-1.6, offset N(0,.05), noise .03)"""
    e = A._entry(frame, kind="old"); e["scale"] = float(np.exp(rng.uniform(np.log(0.6), np.log(1.7)))); e["angle"] = float(rng.uniform(0, 360)) if rng.random() < 0.5 else float(90 * rng.integers(4))
    e["hflip"] = bool(rng.random() < 0.5); e["gain"] = float(np.exp(rng.uniform(np.log(0.6), np.log(1.6)))); e["offset"] = float(rng.normal(0, 0.05)); return e


def _guard(ins_w, inst_src, M, size, out_ids_src):
    """QC guard: ids whose warped component count changed or whose area deviates > 5 % from s^2*area0 while not cut by the output window are returned (to be set to IGNORE)."""
    bad = []; s2 = abs(np.linalg.det(M[:, :2]))
    for l in out_ids_src:
        m1 = ins_w == l
        if not m1.any(): continue
        ys, xs = np.nonzero(m1); cut = ys.min() <= 1 or xs.min() <= 1 or ys.max() >= size[1] - 2 or xs.max() >= size[0] - 2
        if cut: continue
        a0 = (inst_src == l).sum()
        if abs(m1.sum() / (s2 * a0) - 1) > 0.05 or cv2.connectedComponents(m1.astype(np.uint8), connectivity=8)[0] != cv2.connectedComponents((inst_src == l).astype(np.uint8), connectivity=8)[0]: bad.append(l)
    return bad


def _centre(d, t, entry, P, sampler, rng, fg_prob, contact_prob, img_hw):
    H, W = img_hw; inst = d.inst_full[t]; lab = d.targets[t][0]; s = entry["scale"]
    if P is None: return W / 2, H / 2
    if sampler in ("E1", "E2") and rng.random() < 0.5:
        ids = [int(l) for l in np.unique(inst)[1:]]; fit = []
        for l in ids:
            ys, xs = np.nonzero(inst == l); ext = max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) * s * 1.15
            if ext <= P: fit.append((l, (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2))
        if fit:                                                                  # size-stratified: uniform over the cells that fit (small and large alike)
            _, cy, cx = fit[rng.integers(len(fit))]; return cx + rng.normal(0, P / 24 / s), cy + rng.normal(0, P / 24 / s)
    if sampler == "E2" and rng.random() < 0.2:
        if not hasattr(d, "_cpix"): d._cpix = {}
        if t not in d._cpix: d._cpix[t] = np.nonzero(contact_map(inst.astype(np.int32)))
        cp = d._cpix[t]
        if len(cp[0]): k = rng.integers(len(cp[0])); return float(cp[1][k]) + rng.normal(0, P / 8 / s), float(cp[0][k]) + rng.normal(0, P / 8 / s)
    if contact_prob > 0:
        if not hasattr(d, "_cpix"): d._cpix = {}
        if t not in d._cpix: d._cpix[t] = np.nonzero(contact_map(inst.astype(np.int32)))
        cp = d._cpix[t]
        if len(cp[0]) and rng.random() < contact_prob: k = rng.integers(len(cp[0])); return float(cp[1][k]) + rng.normal(0, P / 8 / s), float(cp[0][k]) + rng.normal(0, P / 8 / s)
    if rng.random() < fg_prob and (lab == 1).any():
        ys, xs = np.nonzero(lab == 1); k = rng.integers(len(ys)); return float(xs[k]) + rng.normal(0, P / 6 / s), float(ys[k]) + rng.normal(0, P / 6 / s)
    return rng.uniform(0, W), rng.uniform(0, H)


def make_batch_v7(d, policy, manifest, size, bs, rng, want, sampler="E0", targets="crop", guard=False, contact_prob=0.0, fg_prob=0.7, counters=None):
    """d: SeqDataMulti of the TRAIN sequence. size: int patch or "full". Returns X (bs,1,h,w), Y, W, aux (+counters updated in place)."""
    Hs, Ws = next(iter(d.img.values())).shape; P = None if size == "full" else int(size); oh, ow = (Hs, Ws) if P is None else (P, P)
    X = np.zeros((bs, 1, oh, ow), np.float32); Y = np.full((bs, oh, ow), IGNORE, np.uint8); Wt = np.zeros((bs, oh, ow), np.float32)
    aux = {k: np.zeros((bs, oh, ow), np.float32) for k in list(want) + ["core", "topo"]}
    for i in range(bs):
        if policy == "N": e = manifest[rng.integers(len(manifest))]; t = e["frame"]
        else: t = d.train_frames[rng.integers(len(d.train_frames))]; e = old_entry(rng, t)
        img, (lab, wt), inst = d.img[t], d.targets[t], d.inst_full[t]
        cx, cy = _centre(d, t, e, P, sampler, rng, fg_prob, contact_prob, img.shape)   # v11: H, W of THIS image (identical for the single-size real sequences)
        M = affine_hw(e, cx, cy, ow, oh)
        x = cv2.warpAffine(img, M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        y = cv2.warpAffine(lab, M, (ow, oh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)
        w = cv2.warpAffine(wt, M, (ow, oh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ins = A.warp_labels_smooth(inst, M, (ow, oh))
        if targets == "canvas":
            Mb = affine_hw(e, cx, cy, ow + 2 * MARGIN, oh + 2 * MARGIN); ins_big = A.warp_labels_smooth(inst, Mb, (ow + 2 * MARGIN, oh + 2 * MARGIN))
        if guard:
            bad = _guard(ins, inst, M, (ow, oh), [int(v) for v in np.unique(ins)[1:]])
            if bad: ins = np.where(np.isin(ins, bad), 0, ins); y = np.where(np.isin(A.warp_labels_smooth(inst, M, (ow, oh)), bad), IGNORE, y).astype(np.uint8)
        y = np.where(y == IGNORE, IGNORE, (ins > 0).astype(np.uint8)).astype(np.uint8)
        flips = (e["vflip"], e["hflip"])
        def fl(a):
            a = a[::-1] if flips[0] else a
            return np.ascontiguousarray(a[:, ::-1] if flips[1] else a)
        x, y, w, ins = fl(x), fl(y), fl(w), fl(ins)
        if targets == "canvas":
            ins_big = ins_big[::-1] if flips[0] else ins_big; ins_big = np.ascontiguousarray(ins_big[:, ::-1] if flips[1] else ins_big)
        if policy == "N": x = A.photometric(x, e, np.random.default_rng(int(rng.integers(2 ** 31))), float(img.min()), float(img.max()))
        else: x = (x * e["gain"] + e["offset"] + rng.normal(0, 0.03, x.shape)).astype(np.float32)
        ins = np.where(y == IGNORE, 0, ins)
        gold_px = w >= 0.99
        if targets == "canvas":
            big = np.where(np.pad(y == IGNORE, MARGIN, constant_values=True), 0, ins_big)
            if "contact" in want: aux["contact"][i] = contact_map(big)[MARGIN:-MARGIN, MARGIN:-MARGIN]
            if "dist" in want: aux["dist"][i] = distance_map(big)[MARGIN:-MARGIN, MARGIN:-MARGIN]
            if "skel" in want: aux["skel"][i] = skeleton_map(np.where(np.pad(gold_px, MARGIN, constant_values=False), big, 0))[MARGIN:-MARGIN, MARGIN:-MARGIN]
        else:
            if "contact" in want: aux["contact"][i] = contact_map(ins)
            if "dist" in want: aux["dist"][i] = distance_map(ins)
            if "skel" in want: aux["skel"][i] = skeleton_map(np.where(gold_px, ins, 0))
        core = valid_core(y); topo = valid_core(np.where(gold_px, y, IGNORE).astype(np.uint8))
        if targets == "crop_masked" and ("dist" in want or "skel" in want):
            border = np.zeros(ins.shape, bool)
            for l in np.unique(ins)[1:]:
                m = ins == l; ys, xs = np.nonzero(m)
                if ys.min() == 0 or xs.min() == 0 or ys.max() == oh - 1 or xs.max() == ow - 1: border |= m
            core = core * (~border); topo = topo * (~border)
        aux["core"][i], aux["topo"][i] = core, topo
        X[i, 0], Y[i], Wt[i] = x, y, w
        if counters is not None:
            counters.setdefault("frame_use", {}); counters["frame_use"][t] = counters["frame_use"].get(t, 0) + 1; counters["patches"] = counters.get("patches", 0) + 1; counters["pixels"] = counters.get("pixels", 0) + oh * ow; counters.setdefault("frames", set()).add(t)
            ids = [int(v) for v in np.unique(ins)[1:]]; counters["gold_or_silver_instances"] = counters.get("gold_or_silver_instances", 0) + len(ids)
            for l in ids:
                m = ins == l; ys, xs = np.nonzero(m); cut = ys.min() == 0 or xs.min() == 0 or ys.max() == oh - 1 or xs.max() == ow - 1
                counters["cut"] = counters.get("cut", 0) + int(cut); counters["whole"] = counters.get("whole", 0) + int(not cut)
            counters["contact_px"] = counters.get("contact_px", 0) + int(contact_map(ins).sum())
    return X, Y, Wt, aux
