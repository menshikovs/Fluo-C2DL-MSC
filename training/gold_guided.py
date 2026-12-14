"""v39 library: Gold-Guided Mixed Sampling (GMS25) = controlled replacement of 2 of the 8 historical patches by Gold-guided patches. Historical code path (make_batch_v7) is reused unchanged;
only the crop centre / manifest entry / rng of the guided patches differ. See EXPERIMENT_PROTOCOL_V39.md section 2."""
import sys, hashlib, inspect, time
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage as ndi
ROOT = Path(__file__).resolve().parents[1]; R39 = ROOT / "runs"; sys.path.insert(0, str(ROOT / "src"))
from cellroi.data import IGNORE
from cellroi.components import SeqDataMulti
import augment as A
import sampler as SMP
P = 320; MAXTRY = 8; N_GUIDED = 2; GUIDE_SEED = [39, 20261201]; GOLD_W = 0.99
def H(*arrs):
    h = hashlib.sha256(); [h.update(np.ascontiguousarray(a).tobytes()) for a in arrs]; return h.hexdigest()[:16]
# ---------------- recording variants of the historical sampler (same source code, one inserted line) ----------------
_k = "        M = affine_hw(e, cx, cy, ow, oh)\n"; _src0 = inspect.getsource(SMP.make_batch_v7); assert _src0.count(_k) == 1
def _build(name, forced):
    s = _src0.replace("def make_batch_v7(", f"def {name}(").replace(_k, _k + "        _REC.append(dict(t=t, e=e, cx=cx, cy=cy, M=M.copy()))\n", 1)
    ns = dict(SMP.__dict__); ns["_REC"] = []
    if forced: ns["_centre"] = lambda *a, **k: ns["_FORCED"][0]; ns["_FORCED"] = [None]
    exec(s, ns); return ns[name], ns
hist_batch, _nsH = _build("make_batch_hist", False); guided_batch, _nsG = _build("make_batch_guided", True)
def hist8(d, man, rng):
    _nsH["_REC"].clear(); X, Y, W, aux = hist_batch(d, "N", man, P, 8, rng, (), sampler="E0", targets="crop", guard=False); return X, Y, W, aux, list(_nsH["_REC"])
# ---------------- Gold pool ----------------
class GoldPool:
    def __init__(self, d):
        self.d = d; self.recs = []; self.elig = {}; self.skipped = []; self.by_frame = {}
        for t in sorted(d.train_frames):
            g = d.gold.get(t)
            if g is None: continue
            lab, wt = d.targets[t]; objs = ndi.find_objects(g.astype(np.int32))
            for l in np.unique(g)[1:]:
                l = int(l); m = (g == l) & (lab == 1) & (wt >= GOLD_W); n = int(m.sum()); sl = objs[l - 1]
                full = int((g == l).sum())
                if n == 0: self.skipped.append(dict(t=int(t), id=l, gold_px=full)); continue
                ys, xs = np.nonzero(m); bb = [int(sl[0].start), int(sl[0].stop), int(sl[1].start), int(sl[1].stop)]; Hh, Ww = g.shape
                edge = bool(bb[0] == 0 or bb[2] == 0 or bb[1] == Hh or bb[3] == Ww)
                self.elig[(int(t), l)] = (ys.astype(np.int32), xs.astype(np.int32)); self.recs.append(dict(t=int(t), id=l, gold_px=full, eligible_px=n, bbox=bb, frame_edge_truncated=edge)); self.by_frame.setdefault(int(t), []).append(l)
        self.frames = sorted(self.by_frame); F = len(self.frames)
        for r in self.recs: r["P_instance"] = 1.0 / F / len(self.by_frame[r["t"]])
# ---------------- guided patch ----------------
def guided_patch(d, pool, mf, rng, t, l):
    """returns (X,Y,W,core,topo, meta) or (None, meta). Attempts re-draw entry, anchor and jitter from the GUIDED rng."""
    ys, xs = pool.elig[(t, l)]; mask_src = np.where(d.gold[t] == l, 1, 0).astype(np.uint16); fails = []
    for k in range(1, MAXTRY + 1):
        e = mf[t][int(rng.integers(len(mf[t])))]; j = int(rng.integers(len(ys))); ax, ay = float(xs[j]), float(ys[j]); s = e["scale"]
        cx = ax + float(rng.normal(0, P / 6 / s)); cy = ay + float(rng.normal(0, P / 6 / s)); M = SMP.affine_hw(e, cx, cy, P, P); qx, qy = M @ np.array([ax, ay, 1.0])
        if not (0 <= qx < P and 0 <= qy < P): fails.append("anchor_outside_crop"); continue
        _nsG["_FORCED"][0] = (cx, cy); _nsG["_REC"].clear()
        X, Y, W, aux = guided_batch(d, "N", [e], P, 1, rng, (), sampler="E0", targets="crop", guard=False); rec = _nsG["_REC"][0]
        mw = A.warp_labels_smooth(mask_src, rec["M"], (P, P)); mw = mw[::-1] if e["vflip"] else mw; mw = np.ascontiguousarray(mw[:, ::-1] if e["hflip"] else mw)
        okpx = (mw > 0) & (Y[0] == 1) & (W[0] >= GOLD_W)
        if okpx.any(): return (X[0, 0], Y[0], W[0], aux["core"][0], aux["topo"][0]), dict(ok=True, attempts=k, fails=fails, t=int(t), inst=int(l), anchor=(ax, ay), M=rec["M"], selected_px_in_crop=int(okpx.sum()), kind=e["kind"])
        fails.append("selected_gold_absent_after_transform")
    return None, dict(ok=False, attempts=MAXTRY, fails=fails, t=int(t), inst=int(l))
def patch_stats(y, w, x=None):
    ign = (y == IGNORE) | (w <= 0); g = (y == 1) & (w >= GOLD_W) & ~ign; sp = (y == 1) & ~g & ~ign; ng = (y == 0) & ~ign
    return dict(gold_px=int(g.sum()), silver_px=int(sp.sum()), neg_px=int(ng.sum()), ign_px=int(ign.sum()), gold_wmass=float(w[g].sum()), wmass=float(w[~ign].sum()), pos_wmass=float(w[(y == 1) & ~ign].sum()), n_cc=int(ndi.label((y == 1) & ~ign)[1]), xmean=float(x.mean()) if x is not None else 0.0, xstd=float(x.std()) if x is not None else 0.0)
class GMS:
    """batch_fn(rng) for cellroi.trainer.train. rng = trainer's historical rng (consumed exactly as in G0). Logs one row per slot (kind: 0 retained hist, 1 guided, 2 fallback(hist kept), 3 discarded hist)."""
    def __init__(self, d, man, tr, n_guided=N_GUIDED, record=True):
        self.d, self.man, self.n = d, man, n_guided; self.pool = GoldPool(d)
        if not self.pool.frames: raise ValueError('empty Gold pool')
        self.g = np.random.default_rng(np.random.SeedSequence(GUIDE_SEED + [int(tr)]))
        self.mf = {}
        for e in man: self.mf.setdefault(e["frame"], []).append(e)
        self.rows = []; self.step = 0; self.record = record; self.h_orig = hashlib.sha256(); self.h_ret = hashlib.sha256(); self.h_gui = hashlib.sha256(); self.h_fin = hashlib.sha256(); self.stream = {}
        self.t_hist = 0.0; self.t_guided = 0.0; self.t_retry = 0.0; self.nb = 0; self.fail_reasons = {}; self.attempt_hist = {}
    def __call__(self, rng):
        t0 = time.perf_counter(); X, Y, W, aux, rec = hist8(self.d, self.man, rng); t1 = time.perf_counter(); self.t_hist += t1 - t0; self.step += 1
        for a in (X, Y, W): self.h_orig.update(np.ascontiguousarray(a).tobytes())
        pos = np.sort(self.g.choice(8, self.n, replace=False)); keep = [i for i in range(8) if i not in set(pos)]
        for a in (X[keep], Y[keep], W[keep]): self.h_ret.update(np.ascontiguousarray(a).tobytes())
        rows = []; org_stats = {i: patch_stats(Y[i], W[i], X[i, 0]) for i in range(8)}
        for p in pos:
            tg = time.perf_counter(); fr = self.pool.frames[int(self.g.integers(len(self.pool.frames)))]; ids = self.pool.by_frame[fr]; l = ids[int(self.g.integers(len(ids)))]
            out, meta = guided_patch(self.d, self.pool, self.mf, self.g, fr, l); dt = time.perf_counter() - tg; self.t_guided += dt
            if meta["attempts"] > 1: self.t_retry += dt
            self.attempt_hist[meta["attempts"]] = self.attempt_hist.get(meta["attempts"], 0) + 1
            for f in meta["fails"]: self.fail_reasons[f] = self.fail_reasons.get(f, 0) + 1
            rows.append(dict(step=self.step, slot=int(p), kind=3, t=int(rec[p]["t"]), inst=-1, M=rec[p]["M"].ravel()[:6].tolist(), **org_stats[int(p)]))   # the discarded historical patch (not training exposure)
            if out is None:
                rows.append(dict(step=self.step, slot=int(p), kind=2, t=int(rec[p]["t"]), inst=-1, M=rec[p]["M"].ravel()[:6].tolist(), attempts=meta["attempts"], sel_t=meta["t"], sel_inst=meta["inst"], **org_stats[int(p)]))
            else:
                x, y, w, core, topo = out; X[p, 0], Y[p], W[p] = x, y, w; aux["core"][p], aux["topo"][p] = core, topo
                for a in (x, y, w): self.h_gui.update(np.ascontiguousarray(a).tobytes())
                rows.append(dict(step=self.step, slot=int(p), kind=1, t=meta["t"], inst=meta["inst"], M=meta["M"].ravel()[:6].tolist(), attempts=meta["attempts"], sel_t=meta["t"], sel_inst=meta["inst"], sel_px=meta["selected_px_in_crop"], **patch_stats(y, w, x)))
        for i in keep: rows.append(dict(step=self.step, slot=int(i), kind=0, t=int(rec[i]["t"]), inst=-1, M=rec[i]["M"].ravel()[:6].tolist(), **org_stats[i]))
        for a in (X, Y, W): self.h_fin.update(np.ascontiguousarray(a).tobytes())
        if self.step <= 3 or self.step % 250 == 0: self.stream[self.step] = dict(original=self.h_orig.hexdigest()[:16], retained=self.h_ret.hexdigest()[:16], guided=self.h_gui.hexdigest()[:16], final=self.h_fin.hexdigest()[:16])
        if self.record: self.rows += rows
        self.nb += 1; return X, Y, W, aux
def make_model(base=24):
    from cellroi.models import UNet
    return UNet(1, base, 4, {"fg": 1})
