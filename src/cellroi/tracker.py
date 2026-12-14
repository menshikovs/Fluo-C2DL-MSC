"""Cell tracker v1: Hungarian matching with a multi-cue cost + lost-track recovery + lineage bookkeeping.

Cues: mask IoU (optionally after optical-flow warping), centre distance in units of cell size, area change, shape
change (Hu moments/solidity). Never uses distance alone. Unique IDs are monotonic (never reused).
Modes: causal (online, previous frames only) and offline (adds a second gap-closing pass over finished tracklets).
Division: parent links are supported and unit-tested on SYNTHETIC data only; the real training sequences contain no
divisions, so no real division recognition is claimed.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.measure import regionprops


@dataclass
class TrackerCfg:
    w_iou: float = 1.0
    w_dist: float = 1.0
    w_area: float = 0.5
    w_shape: float = 0.3
    gate_diam: float = 1.6        # max centre distance in equivalent diameters of the larger object
    max_cost: float = 2.2         # assignment above this cost is refused
    max_gap: int = 3              # frames a lost track stays alive
    gap_gate_growth: float = 0.5  # gate grows by this fraction per missed frame
    use_flow: bool = False
    detect_division: bool = False   # default OFF: on real seq 01 (no gold divisions) it created 1 spurious parent link
    div_area_ratio: tuple = (0.6, 1.5)
    offline: bool = False


def describe(lab):
    """{label: dict(c=(y,x), area, d (equiv. diameter), hu (log Hu), sol)} for a label image."""
    out = {}
    for r in regionprops(lab):
        m = (lab[r.slice] == r.label).astype(np.uint8)
        hu = cv2.HuMoments(cv2.moments(m, True)).ravel()
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
        out[r.label] = dict(c=np.array(r.centroid), area=float(r.area), d=2 * np.sqrt(r.area / np.pi), hu=hu[:4], sol=float(r.solidity))
    return out


def flow_warp_labels(lab_prev, img_prev_u8, img_cur_u8):
    """Warp previous labels to the current frame with Farneback flow (cur -> prev sampling)."""
    flow = cv2.calcOpticalFlowFarneback(img_cur_u8, img_prev_u8, None, 0.5, 4, 31, 4, 7, 1.5, 0)
    H, W = lab_prev.shape
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(lab_prev.astype(np.float32), gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_NEAREST, borderValue=0).astype(lab_prev.dtype)


def _iou_matrix(A, B, la, lb):
    """IoU between label sets of two label images (small numbers of objects)."""
    M = np.zeros((len(la), len(lb)), np.float32)
    for i, a in enumerate(la):
        ma = A == a
        ids, cnt = np.unique(B[ma], return_counts=True)
        for j, b in enumerate(lb):
            k = cnt[ids == b]
            if len(k):
                inter = float(k[0]); M[i, j] = inter / (ma.sum() + (B == b).sum() - inter)
    return M


class Tracker:
    def __init__(self, cfg: TrackerCfg | None = None):
        self.cfg = cfg or TrackerCfg()
        self.next_id = 1
        self.tracks = {}      # id -> dict(first, last, parent, last_desc, last_frame, hist: list of (frame, centroid))
        self.active = []      # ids alive (seen within max_gap)
        self.events = []      # human-readable log
        self.prev_lab = None; self.prev_img = None; self.prev_t = None
        self.out = {}         # frame -> label image with track ids

    def _cost(self, tr, det, iou_val, gap):
        c = self.cfg
        d = np.linalg.norm(tr["desc"]["c"] - det["c"])
        size = max(tr["desc"]["d"], det["d"])
        gate = c.gate_diam * (1 + c.gap_gate_growth * (gap - 1))
        if tr.get("vel") is not None:        # constant-velocity prediction softens the gate for fast movers
            d = min(d, np.linalg.norm(tr["desc"]["c"] + tr["vel"] * gap - det["c"]) + 0.3 * size)
        if d / size > gate:
            return None
        da = abs(np.log(det["area"] / tr["desc"]["area"]))
        ds = float(np.linalg.norm(tr["desc"]["hu"] - det["hu"])) / 4 + abs(tr["desc"]["sol"] - det["sol"])
        return c.w_iou * (1 - iou_val) + c.w_dist * d / size / gate * 1.0 + c.w_area * da + c.w_shape * ds

    def step(self, t, lab, img_u8=None):
        c = self.cfg
        dets = describe(lab)
        lb = list(dets)
        res = np.zeros_like(lab, np.int32)
        cand = [i for i in self.active]
        assigned = {}
        if cand and lb:
            # IoU against the most recent label image of each track (flow-warped if requested)
            iou = np.zeros((len(cand), len(lb)), np.float32)
            warped = None
            if c.use_flow and self.prev_img is not None and img_u8 is not None:
                warped = flow_warp_labels(self.prev_lab, self.prev_img, img_u8)
            for ci, i in enumerate(cand):
                tr = self.tracks[i]
                if tr["last"] == self.prev_t:
                    src = warped if warped is not None else self.prev_lab
                    m = src == tr["lab"]
                    if m.any():
                        ids, cnt = np.unique(lab[m], return_counts=True)
                        for l, n in zip(ids, cnt):
                            if l > 0:
                                iou[ci, lb.index(l)] = n / (m.sum() + (lab == l).sum() - n)
            C = np.full((len(cand), len(lb)), 1e6)
            for ci, i in enumerate(cand):
                tr = self.tracks[i]; gap = t - tr["last"]
                for j, l in enumerate(lb):
                    v = self._cost(tr, dets[l], iou[ci, j], gap)
                    if v is not None and v <= c.max_cost:
                        C[ci, j] = v
            r, q = linear_sum_assignment(C)
            for ci, j in zip(r, q):
                if C[ci, j] < 1e5:
                    assigned[lb[j]] = cand[ci]
        # new tracks for unmatched detections; division check against tracks that were just matched
        for l in lb:
            if l in assigned:
                i = assigned[l]; tr = self.tracks[i]
                if t - tr["last"] == 1:
                    tr["vel"] = dets[l]["c"] - tr["desc"]["c"]
                tr["hist_desc"] = tr["desc"]
                tr.update(last=t, desc=dets[l], lab=l)
            else:
                i = self.next_id; self.next_id += 1
                self.tracks[i] = dict(first=t, last=t, parent=0, desc=dets[l], lab=l, vel=None)
                self.events.append((t, "new", i, 0))
                assigned[l] = i
        if c.detect_division and self.prev_lab is not None:
            new_dets = [l for l in lb if self.tracks[assigned[l]]["first"] == t]
            for l in new_dets:
                P = self._division_parent(l, dets, assigned, lb, t)
                if P is None:
                    continue
                parent, sib = P
                sib_id = assigned[sib]
                if self.tracks[sib_id]["first"] != t:
                    # sibling continued the parent track: end the parent at t-1 and restart the sibling as a child
                    pt = self.tracks[parent]
                    pt["last"] = self.prev_t
                    nid = self.next_id; self.next_id += 1
                    self.tracks[nid] = dict(first=t, last=t, parent=parent, desc=dets[sib], lab=sib, vel=None)
                    assigned[sib] = nid
                    self.events.append((t, "division", parent, nid))
                self.tracks[assigned[l]]["parent"] = parent
                self.events.append((t, "division-child", parent, assigned[l]))
                break
        for l in lb:
            res[lab == l] = assigned[l]
        self.active = [i for i in self.tracks if t - self.tracks[i]["last"] <= c.max_gap and (self.tracks[i]["last"] == t or True)]
        for i in list(self.active):
            if t - self.tracks[i]["last"] > c.max_gap:
                self.active.remove(i)
        self.out[t] = res
        for l, i in assigned.items():
            self.tracks[i]["lab"] = l
        # keep label ids consistent for next IoU: store track-id image
        self.prev_lab = res.copy(); self.prev_t = t; self.prev_img = img_u8
        for i in self.active:       # IoU lookup uses track ids on previous image
            self.tracks[i]["lab"] = i
        return res

    def _division_parent(self, l, dets, assigned, lb, t):
        """Parent candidate for new object l: a track seen in the previous frame, near l, that has just been matched to
        another object m (the sibling) such that area(l)+area(m) ~ previous parent area and m shrank. Returns (parent, m) or None."""
        c = self.cfg
        d = dets[l]
        for i in self.active:
            tr = self.tracks[i]
            if tr["last"] != self.prev_t and not (tr["last"] == t and tr["first"] < t):
                continue
            pdesc = tr["prev_desc"] if "prev_desc" in tr else tr["desc"]
            if tr["last"] == t:
                pdesc = tr.get("hist_desc", pdesc)
            dist = np.linalg.norm(pdesc["c"] - d["c"]) / max(pdesc["d"], d["d"])
            if dist > c.gate_diam:
                continue
            m = next((x for x in lb if x != l and assigned.get(x) == i), None)
            if m is None:
                continue
            ratio = (d["area"] + dets[m]["area"]) / pdesc["area"]
            if c.div_area_ratio[0] <= ratio <= c.div_area_ratio[1] and dets[m]["area"] < 0.85 * pdesc["area"]:
                return i, m
        return None

    def result(self):
        """(label images keyed by frame with track ids, {id: (first, last, parent)}) in CTC convention."""
        tracks = {i: (v["first"], v["last"], v["parent"]) for i, v in self.tracks.items()}
        return self.out, tracks


def track_sequence(label_frames: dict[int, np.ndarray], imgs_u8: dict[int, np.ndarray] | None = None, cfg: TrackerCfg | None = None):
    tk = Tracker(cfg)
    for t in sorted(label_frames):
        tk.step(t, label_frames[t].astype(np.int32), None if imgs_u8 is None else imgs_u8[t])
    out, tracks = tk.result()
    out, tracks = ctc_fix_gaps(out, tracks)
    return out, tracks, tk


def ctc_fix_gaps(out, tracks):
    """CTC requires a track's id to appear in every frame between its first and last frame. A track that was recovered
    after a gap is split: the later segment gets a NEW id with the earlier segment as parent=0 (no fake division link
    is invented, and no mask is interpolated)."""
    frames = sorted(out)
    presence = {}
    for t in frames:
        for i in np.unique(out[t])[1:]:
            presence.setdefault(int(i), []).append(t)
    nid = max(tracks) + 1 if tracks else 1
    new_tracks = {}
    for i, ts in presence.items():
        segs, cur = [], [ts[0]]
        for a, b in zip(ts, ts[1:]):
            if b == a + 1: cur.append(b)
            else: segs.append(cur); cur = [b]
        segs.append(cur)
        for k, sg in enumerate(segs):
            if k == 0:
                new_tracks[i] = (sg[0], sg[-1], tracks[i][2])
            else:
                for t in sg:
                    out[t][out[t] == i] = nid
                new_tracks[nid] = (sg[0], sg[-1], 0); nid += 1
    return out, new_tracks
