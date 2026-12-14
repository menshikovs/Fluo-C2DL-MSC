"""v25: Adaptive Marker Extraction + EDT / predicted-region Marker Fusion + Split Merged Markers (autonomous; no GT, no training; frozen foreground / marker maps).
Rules are fixed in EXPERIMENT_PROTOCOL_V25.md before the evaluation. Foreground, watershed energy (component-normalised EDT), connectivity, min_area 60, area filter A0 and RAG E3 parameters are those of v17."""
import sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label as cc_label
from skimage.segmentation import watershed
from skimage.morphology import h_maxima
from . import post as Q
from . import recon_oracle as OR

NOISE = 100            # absolute noise floor (px) for marker regions inside the foreground
LEVELS = {1: (0.50, 0.60), 2: (0.60, 0.75), 3: (0.70, 0.85)}      # (mean prob, max prob) acceptance levels
FUS = dict(claim=0.5, f_inst=0.5, add_mean=0.70, valley_h=0.15, valley_peak=0.80, valley_part=0.25, min_piece=30, thick=4.0)

# ---------------------------------------------------------------------------------------------- adaptive extraction
def adaptive_extract(MP, fg, p, edt_seed=None):
    """seeds = components of MP >= p['seed'] (size >= 30 px); optional hysteresis: seeds grow inside MP >= p['low'] by marker-controlled watershed on -MP (every seed keeps its own label: weak areas cannot merge independent seeds);
    a region is accepted iff: area inside foreground >= NOISE, >= 50 % of its area inside foreground, mean MP >= m_min, max MP >= x_min, and local support: max EDT of the foreground inside the region >= 4 px or it overlaps an existing EDT seed.
    returns int32 label image (consecutive ids)."""
    seeds = cc_label(MP >= p["seed"], connectivity=2); n = int(seeds.max())
    if n == 0: return seeds.astype(np.int32)
    sz = np.bincount(seeds.ravel(), minlength=n + 1); small = np.nonzero(sz < 30)[0]; seeds[np.isin(seeds, small[small > 0])] = 0
    lab = watershed(-MP, seeds, mask=(MP >= p["low"]) | (seeds > 0)) if p.get("low") else seeds
    edt = ndi.distance_transform_edt(fg); mmin, xmin = LEVELS[p["level"]]; out = np.zeros(MP.shape, np.int32); k = 0
    for r, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None: continue
        R = lab[sl] == r; a = int(R.sum()); f = fg[sl] & R; af = int(f.sum())
        if af < NOISE or af < 0.5 * a: continue
        v = MP[sl][R]
        if v.mean() < mmin or v.max() < xmin: continue
        sup = float(edt[sl][R].max()) >= FUS["thick"] or (edt_seed is not None and bool((edt_seed[sl] & R).any()))
        if not sup: continue
        k += 1; out[sl][R] = k
    return out

# ---------------------------------------------------------------------------------------------- fusion
def _valley_split(piece, MP):
    """split a predicted region only if its (smoothed) marker probability has >= 2 confident peaks separated by a valley deeper than h and both parts are >= 25 % of the region"""
    ys, xs = np.nonzero(piece); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; pc = piece[y0:y1, x0:x1]; g = ndi.gaussian_filter(MP[y0:y1, x0:x1].astype(np.float32), 2.0) * pc
    pk = cc_label(h_maxima(g, FUS["valley_h"]) & (g >= FUS["valley_peak"]), connectivity=2)
    if pk.max() < 2: return [piece]
    ws = watershed(-g, pk, mask=pc); a = int(pc.sum()); parts = [ws == i for i in range(1, int(pk.max()) + 1)]
    if sum(int(q.sum()) >= FUS["valley_part"] * a for q in parts) < 2: return [piece]
    out = []
    for q in parts:
        full = np.zeros(piece.shape, bool); full[y0:y1, x0:x1] = q; out.append(full)
    return out

def fuse_frame(P, floor, ML, MP, split=False, rag=True, protect=True, base=None):
    """P: foreground probability; ML: predicted marker label image (pre-foreground, from historical or adaptive extraction); MP: marker probability. Returns (final labels, stage dict)."""
    tm = {}; t0 = time.perf_counter(); v17, st17 = base if base is not None else Q.run(P, dict(merge="cal"), floor, stages=True); tm["base_v17"] = time.perf_counter() - t0
    m = st17["mask"]; cc = st17["cc"]; d = st17["d"]; mk_edt = st17["mk"]; ncc = int(cc.max()); H, W = m.shape
    t0 = time.perf_counter(); pieces = {}
    for r in np.unique(ML)[1:]:
        R = ML == r; mean_p = float(MP[R].mean())
        for c in np.unique(cc[R & m]):
            if c == 0: continue
            pc = R & m & (cc == c)
            if pc.sum() >= FUS["min_piece"]: pieces.setdefault(int(c), []).append(dict(mask=pc, area=int(pc.sum()), mean=mean_p, region=int(r)))
    tm["pieces"] = time.perf_counter() - t0; t0 = time.perf_counter()
    cnt = dict(comps_with_pieces=len(pieces), comps_changed=0, caseA=0, caseA_multi_same_inst=0, caseB_seeds_kept=0, caseC_added=0, caseC_rejected=0, caseD_rejected=0, caseE_kept=0, split_preserved_v17=0, split_new_valley=0, fallback_fewer_markers=0, unchanged_no_decision=0)
    changed = np.zeros(m.shape, bool); mk_new = np.zeros(m.shape, np.int32); prov = {}; nxt = 1; prot_ids = set()
    for c, pcs in pieces.items():
        cm = cc == c; seeds = [int(j) for j in np.unique(mk_edt[cm]) if j > 0]; E = {j: mk_edt == j for j in seeds}; Vc = set(int(x) for x in np.unique(v17[cm]) if x > 0)
        Vj = {}
        for j in seeds:
            vv = v17[E[j]]; vv = vv[vv > 0]; Vj[j] = int(np.bincount(vv).argmax()) if len(vv) else 0
        pcs = sorted(pcs, key=lambda q: -q["area"]); claims = []
        for q in pcs: claims.append([j for j in seeds if (E[j] & q["mask"]).sum() / max(E[j].sum(), 1) >= FUS["claim"]])
        allc = set(j for cl in claims for j in cl); consumed = set(); final = []     # final: (mask, provenance)
        for q, cl in zip(pcs, claims):
            if len(cl) == 1: final.append((q["mask"], "EDT replaced by Region")); consumed |= set(cl); cnt["caseA"] += 1
            elif len(cl) >= 2:
                if len(set(Vj[j] for j in cl)) >= 2:                                    # v17 already separates the seeds
                    if split:
                        ws_e = watershed(-d, np.where(np.isin(mk_edt, cl), mk_edt, 0), mask=cm)
                        for j in cl:
                            part = q["mask"] & (ws_e == j)
                            if part.sum() >= FUS["min_piece"]: final.append((part, "Split Region (preserved v17 split)")); cnt["split_preserved_v17"] += 1
                        consumed |= set(cl)
                    else: cnt["caseE_kept"] += 1                                         # Case E: keep EDT seeds
                else: final.append((q["mask"], "EDT replaced by Region")); consumed |= set(cl); cnt["caseA_multi_same_inst"] += 1     # one v17 instance (long cell with several maxima)
            else:
                ov = np.bincount(v17[q["mask"]], minlength=int(v17.max()) + 1); ov[0] = 0; V = int(ov.argmax()); f = ov[V] / q["area"]
                if f >= FUS["f_inst"] and V > 0:
                    free = [j for j in seeds if Vj[j] == V and j not in allc and j not in consumed]
                    if free: final.append((q["mask"], "EDT replaced by Region")); consumed |= set(free); cnt["caseA"] += 1
                    else: cnt["caseD_rejected"] += 1                                      # second region inside an already represented instance
                elif q["mean"] >= FUS["add_mean"]: final.append((q["mask"], "Added Region")); cnt["caseC_added"] += 1
                else: cnt["caseC_rejected"] += 1
        if split:                                                                         # valley split of single-seed regions (new splits)
            nf = []
            for mask_, pv in final:
                if pv == "Split Region (preserved v17 split)": nf.append((mask_, pv)); continue
                parts = _valley_split(mask_, MP)
                if len(parts) >= 2: nf += [(q_, "Split Region (marker-probability valley)") for q_ in parts]; cnt["split_new_valley"] += len(parts) - 1
                else: nf.append((mask_, pv))
            final = nf
        kept = [j for j in seeds if j not in consumed]; cnt["caseB_seeds_kept"] += sum(1 for j in kept if j not in allc)
        if not final or len(final) + len(kept) < len(Vc): cnt["fallback_fewer_markers" if final and len(final) + len(kept) < len(Vc) else "unchanged_no_decision"] += 1; continue
        changed |= cm; used = np.zeros(m.shape, bool)
        for mask_, pv in final:
            mk_new[mask_ & ~used] = nxt; prov[nxt] = pv; prot_ids.add(nxt); used |= mask_; nxt += 1
        for j in kept:
            e = E[j] & ~used
            if e.sum() >= 10: mk_new[e] = nxt; prov[nxt] = "EDT only"; nxt += 1
        cnt["comps_changed"] += 1
    tm["fusion"] = time.perf_counter() - t0
    if not changed.any():
        return v17, dict(mask=m, lab_ws=st17["lab_ws"], lab_merged=st17["lab_merged"], removed=st17["removed"], n_merged=st17["n_merged"], timing=tm, cc=cc, mk=mk_edt, d=d, meta=dict(cnt, n_final_markers=0), prov={}, pre_rag=v17, changed=changed)
    t0 = time.perf_counter(); ws = watershed(-d, np.where(changed, mk_new, 0), mask=changed); lab = np.zeros(m.shape, np.int32); k = 0; protected = []
    base = int(v17.max()) + 1
    for l in np.unique(ws)[1:]:
        comp = ndi.binary_fill_holes(ws == l) & changed
        if comp.sum() >= 60: k += 1; lab[comp & (lab == 0)] = base + k - 1 + 0; (protected.append(base + k - 1) if int(l) in prot_ids else None)
    tm["ws"] = time.perf_counter() - t0; lab_ws_new = lab.copy(); n_merge = 0; n_two = 0
    if rag and lab.any():
        t0 = time.perf_counter(); sub = lab.copy(); ids = [int(x) for x in np.unique(sub)[1:]]; mp = {x: i + 1 for i, x in enumerate(ids)}; rel = np.zeros_like(sub)
        for x in ids: rel[sub == x] = mp[x]
        rel, n_merge, n_two = OR.merge_protected(rel, P, d, Q.MERGE["cal"], set(mp[x] for x in protected if x in mp), forbid=bool(protect)); lab = np.where(rel > 0, rel + base, 0).astype(np.int32); tm["rag"] = time.perf_counter() - t0
    pre = lab_ws_new
    t0 = time.perf_counter(); new_f, removed = Q.area_filter(lab, P, floor, "A0"); tm["area"] = time.perf_counter() - t0
    keep = np.where(~changed, v17, 0); out = np.zeros(m.shape, np.int32); k = 0
    for l in np.unique(keep)[1:]: k += 1; out[keep == l] = k
    for l in np.unique(new_f)[1:]: k += 1; out[new_f == l] = k
    pre_out = np.zeros(m.shape, np.int32); k = 0
    for l in np.unique(keep)[1:]: k += 1; pre_out[keep == l] = k
    pf, _ = Q.area_filter(pre, P, floor, "A0")
    for l in np.unique(pf)[1:]: k += 1; pre_out[pf == l] = k
    mk_all = np.where(changed, mk_new, mk_edt)
    return out, dict(mask=m, lab_ws=np.where(changed, lab_ws_new, v17), lab_merged=np.where(changed, lab, v17), removed=removed, n_merged=n_merge, timing=tm, cc=cc, mk=mk_all, d=d, meta=dict(cnt, n_final_markers=len(prov), n_merged_two_marker=n_two), prov=prov, pre_rag=pre_out, changed=changed)
