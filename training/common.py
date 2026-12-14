"""Full-training-set (Seq01+Seq02) release training library for CTC submission 1.0.
The historical batch code (cellroi_v7.sampler.make_batch_v7, lib_v39 guided patch) is REUSED; the only new sampling-level decision is the per-slot sequence draw (P=0.5 each) inserted as ONE line at the top of the slot loop."""
import os, sys, inspect, hashlib
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; RES = ROOT
for p in ("src", "training"): sys.path.insert(0, str(ROOT / p))
import numpy as np, torch, cv2
from scipy import ndimage as ndi
import sampler as SMP
from cellroi.components import SeqDataMulti
from cellroi.unet import UNet
import augment as A
from losses import make_loss
from marker_data import SeqDataTRA
import gold_guided as V39
SEQS = ("01", "02"); MODELS = ("u24", "gms25", "b0"); SEED = 0; STEPS = 6000; BS = 8; P = 320; LR = 2e-3; WD = 1e-4; CLIP = 5.0; GUIDE_SEED = [39, 20261201, 0]; INIT_HASH = "1af17e849ac01925"
def apply_determinism():
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.set_float32_matmul_precision("highest"); torch.set_num_threads(4); cv2.setNumThreads(1)
def runtime_settings():
    return dict(cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic, deterministic_algorithms=torch.are_deterministic_algorithms_enabled(), warn_only=torch.is_deterministic_algorithms_warn_only_enabled(), tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32, matmul_precision=torch.get_float32_matmul_precision(), cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG"), torch_threads=torch.get_num_threads(), cv2_threads=cv2.getNumThreads(), torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0))
def H(arrs):
    h = hashlib.sha256()
    for a in arrs: h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
def make_model(): torch.manual_seed(SEED); return UNet(1, 24, 4, {"fg": 1})
def init_hash(model): return V39.H(*[p.detach().cpu().numpy() for p in model.parameters()])
def load_data(kind):
    """per sequence: (SeqData, A4 manifest). FG models: historical gold+silver masked supervision; B0: binary TRA>0 (SeqDataTRA)."""
    out = {}
    for s in SEQS:
        d = SeqDataTRA(s) if kind == "b0" else SeqDataMulti(s, "gold+silver"); out[s] = (d, A.build_manifest(d.train_frames, "A4"))
    return out
# ---------------------------------------------------------------- balanced historical batch (two inserted lines, rest is the historical source)
_SRC = inspect.getsource(SMP.make_batch_v7); _LOOP = "    for i in range(bs):\n"; _AFF = "        M = affine_hw(e, cx, cy, ow, oh)\n"
assert _SRC.count(_LOOP) == 1 and _SRC.count(_AFF) == 1
_src = _SRC.replace("def make_batch_v7(", "def make_batch_balanced(").replace(_LOOP, _LOOP + "        _sq, d, manifest = _PICK(rng)\n").replace(_AFF, _AFF + "        _REC.append(dict(seq=_sq, t=t, cx=cx, cy=cy, M=M.copy()))\n")
_NS = dict(SMP.__dict__); exec(_src, _NS)
def balanced_pick(data):
    def pick(rng):
        s = SEQS[int(rng.random() >= 0.5)]; return (s, *data[s])
    return pick
def balanced_batch(data, rng, bs=BS, pick=None):
    _NS["_PICK"] = pick or balanced_pick(data); _NS["_REC"] = []
    d0, m0 = data[next(iter(data))]; X, Y, W, aux = _NS["make_batch_balanced"](d0, "N", m0, P, bs, rng, (), sampler="E0", targets="crop", guard=False)
    return X, Y, W, aux, _NS["_REC"]
class PlainSampler:
    def __init__(self, data, pick=None): self.data, self.pick = data, pick
    def __call__(self, rng):
        X, Y, W, aux, rec = balanced_batch(self.data, rng, pick=self.pick); return X, Y, W, [dict(seq=r["seq"], t=r["t"], guided=False) for r in rec]
    def state(self): return {}
    def load(self, s): pass
class GuidedSampler:
    """GMS25 on two sequences: the historical 8-slot batch (balanced), then 2 slots replaced by Gold-guided patches; each guided patch draws its sequence with P=0.5 from the GUIDED rng, then frame / instance uniformly as historically."""
    def __init__(self, data, pick=None, guide_seed=GUIDE_SEED, gpick=None):
        self.data, self.pick, self.gpick = data, pick, gpick; self.pool = {s: V39.GoldPool(data[s][0]) for s in data}; self.g = np.random.default_rng(np.random.SeedSequence(guide_seed)); self.mf = {}; self.fallback = 0; self.fails = {}
        for s, (d, man) in data.items():
            assert self.pool[s].frames, "empty Gold pool " + s; self.mf[s] = {}
            for e in man: self.mf[s].setdefault(e["frame"], []).append(e)
    def __call__(self, rng):
        X, Y, W, aux, rec = balanced_batch(self.data, rng, pick=self.pick); info = [dict(seq=r["seq"], t=r["t"], guided=False) for r in rec]
        pos = np.sort(self.g.choice(8, V39.N_GUIDED, replace=False))
        for p in pos:
            s = self.gpick(self.g) if self.gpick else SEQS[int(self.g.random() >= 0.5)]; pool = self.pool[s]; fr = pool.frames[int(self.g.integers(len(pool.frames)))]; ids = pool.by_frame[fr]; l = ids[int(self.g.integers(len(ids)))]
            out, meta = V39.guided_patch(self.data[s][0], pool, self.mf[s], self.g, fr, l)
            for f in meta["fails"]: self.fails[f] = self.fails.get(f, 0) + 1
            if out is None: self.fallback += 1
            else:
                x, y, w, core, topo = out; X[p, 0], Y[p], W[p] = x, y, w; info[int(p)] = dict(seq=s, t=meta["t"], guided=True, inst=meta["inst"])
        return X, Y, W, info
    def state(self): return dict(g=self.g.bit_generator.state, fallback=self.fallback, fails=self.fails)
    def load(self, s): self.g.bit_generator.state = s["g"]; self.fallback = s["fallback"]; self.fails = s["fails"]
def make_sampler(kind, data): return GuidedSampler(data) if kind == "gms25" else PlainSampler(data)
