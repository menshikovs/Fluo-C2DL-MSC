"""v23 marker-controlled instance reconstruction (ORACLE diagnostics; uses GT marker information, never a practical result).
Same code path as cellroi_v17.post (foreground -> components -> normalised EDT -> markers -> watershed(-d) -> hole fill -> min_area -> optional RAG -> area filter); only the marker source changes.
Foreground is never modified; no pixel is added from GT; Gold SEG masks are not used as boundaries."""
import sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label as cc_label, regionprops
from skimage.segmentation import watershed
from . import post as Q

def tra_points(tra):
    """one point per TRA region: argmax of the EDT of the region (inside the region by construction). -> list of (y, x, tra_id)"""
    out = []
    for l in np.unique(tra)[1:]:
        m = tra == l; ys, xs = np.nonzero(m); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; e = ndi.distance_transform_edt(np.pad(m[y0:y1, x0:x1], 1))[1:-1, 1:-1]
        k = np.unravel_index(np.argmax(e), e.shape); out.append((int(y0 + k[0]), int(x0 + k[1]), int(l)))
    return out

def build_markers(kind, fg, cc, tra=None, pts=None, project=0):
    """kind 'region': tra label image; 'point': list pts [(y, x, id)]. returns (marker label image int32, meta dict, status list [(id, status)]).
    status: inside (fully / point in fg), partial (region only), projected, outside (unavailable)."""
    mk = np.zeros(fg.shape, np.int32); n = 0; st = []
    if kind == "region":
        for l in np.unique(tra)[1:]:
            r = tra == l; inter = r & fg
            if not inter.any(): st.append((int(l), "outside")); continue
            for c in np.unique(cc[inter]): n += 1; mk[inter & (cc == c)] = n
            st.append((int(l), "inside" if inter.sum() == r.sum() else "partial"))
    else:
        idx = None
        for (y, x, l) in pts:
            y = int(np.clip(y, 0, fg.shape[0] - 1)); x = int(np.clip(x, 0, fg.shape[1] - 1))
            if fg[y, x]: n += 1; mk[y, x] = n; st.append((l, "inside")); continue
            if project > 0:
                if idx is None: dist, idx = ndi.distance_transform_edt(~fg, return_indices=True)
                if dist[y, x] <= project: yy, xx = idx[0][y, x], idx[1][y, x]; n += 1; mk[yy, xx] = n; st.append((l, "projected")); continue
            st.append((l, "outside"))
    return mk, st

def merge_protected(lab, P, d, rule, prot, forbid=False):
    """cellroi_v17.post.merge_instances (same greedy rule) but pairs of two oracle-marker instances (labels in prot) are not merged; counts the merges of two marker instances when prot is None-guard disabled"""
    lab = lab.copy(); n_merged = 0; n_two_marker = 0; maxe = {}; prot = set(prot); flag = {l: (l in prot) for l in np.unique(lab)[1:]}
    def me(l):
        if l not in maxe:
            ys, xs = np.nonzero(lab == l); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; c = np.pad(lab[y0:y1, x0:x1] == l, 1); maxe[l] = float(ndi.distance_transform_edt(c).max())
        return maxe[l]
    while True:
        best = None
        for (a, b), pts in Q._pairs(lab).items():
            if forbid and flag.get(a) and flag.get(b): continue
            pts = np.array(pts); L = len(pts); neck = L / (2 * max(min(me(a), me(b)), 1.0)); bp = float(np.mean(np.r_[P[pts[:, 0], pts[:, 1]], P[pts[:, 2], pts[:, 3]]])); bd = float(np.mean(np.r_[d[pts[:, 0], pts[:, 1]], d[pts[:, 2], pts[:, 3]]]))
            if neck < rule["neck"] or bp < rule["p"] or bd < rule["d"]: continue
            u = (lab == a) | (lab == b); ys, xs = np.nonzero(u); crop = u[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; rp = regionprops(crop.astype(np.uint8))[0]
            if rp.solidity < rule["sol"]: continue
            if best is None or neck > best[0]: best = (neck, a, b)
        if best is None: break
        _, a, b = best; n_two_marker += int(bool(flag.get(a) and flag.get(b))); flag[a] = bool(flag.get(a) or flag.get(b)); lab[lab == b] = a; maxe.pop(a, None); maxe.pop(b, None); n_merged += 1
    out = np.zeros_like(lab); k = 0
    for l in np.unique(lab)[1:]: k += 1; out[lab == l] = k
    return out, n_merged, n_two_marker

def run_oracle(P, cfg, floor, kind="region", tra=None, pts=None, hybrid=True, project=0, merge=None, protect=False):
    """one frame. returns (final labels, stage dict compatible with eval diagnostics)"""
    c = {**Q.BASE, **cfg}; tm = {}; t0 = time.perf_counter(); m = Q.foreground(P, c); tm["fg"] = time.perf_counter() - t0
    t0 = time.perf_counter(); cc = cc_label(m, connectivity=2); d, e = Q.edt_norm(m, cc, c["sigma"]); mk, status = build_markers(kind, m, cc, tra, pts, project); tm["marker"] = time.perf_counter() - t0
    t0 = time.perf_counter(); ws = watershed(-d, mk, mask=m) if mk.any() else np.zeros(m.shape, np.int32); lab = np.zeros(m.shape, np.int32); k = 0; prot = []
    for l in np.unique(ws)[1:]:
        comp = ndi.binary_fill_holes(ws == l)
        if comp.sum() >= c["min_area"]: k += 1; lab[comp & (lab == 0)] = k; prot.append(k)
    comps_mk = np.unique(cc[mk > 0]); comps_mk = comps_mk[comps_mk > 0]
    if hybrid:
        base, _ = Q.ws_instances(m, c); nomk = m & ~np.isin(cc, comps_mk)
        for l in np.unique(base[nomk]):
            if l > 0: k += 1; lab[(base == l) & nomk & (lab == 0)] = k
    tm["ws"] = time.perf_counter() - t0; lab_ws = lab; n_merge = 0; n_two = 0
    if merge:
        t0 = time.perf_counter(); lab, n_merge, n_two = merge_protected(lab, P, d, Q.MERGE[merge], prot, forbid=protect); tm["merge"] = time.perf_counter() - t0
    t0 = time.perf_counter(); out, removed = Q.area_filter(lab, P, floor, c["area"]); tm["area"] = time.perf_counter() - t0
    ncomp = int(cc.max()); per = np.bincount(cc[mk > 0], minlength=ncomp + 1)[1:] if ncomp else np.array([])
    ids_with = {}
    for lbl in np.unique(mk)[1:]: ids_with.setdefault(int(cc[mk == lbl][0]), set()).add(int(lbl))
    meta = dict(n_merged_two_marker=n_two, n_tra=len(status), n_inside=sum(s == "inside" for _, s in status), n_partial=sum(s == "partial" for _, s in status), n_projected=sum(s == "projected" for _, s in status), n_unavailable=sum(s == "outside" for _, s in status), n_markers=int(len(np.unique(mk)) - 1),
                n_components=ncomp, n_comp_with_marker=int(len(comps_mk)), n_comp_no_marker=ncomp - int(len(comps_mk)), n_comp_multi_marker=int(sum(len(v) >= 2 for v in ids_with.values())))
    return out, dict(mask=m, lab_ws=lab_ws, lab_merged=lab, removed=removed, n_merged=n_merge, timing=tm, cc=cc, mk=mk, d=d, n_markers=meta["n_markers"], meta=meta, status=status)
