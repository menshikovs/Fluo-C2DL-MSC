"""Cell ROI release pipeline (frozen historical v40.1 R1-V12): three networks -> Adaptive F2 -> V12 -> FOI handling -> tracking -> CTC export. Annotation-free."""
from __future__ import annotations
import json, re, time
from pathlib import Path
import numpy as np
import tifffile
import torch

from .unet import UNet
from .normalize import normalize
from .tiling import tile_outputs, aggregate
from .sizefloor import area_weighted_median_area
from . import post
from .fusion import adaptive_extract
from .recon_oracle import run_oracle
from .refine import Frame
from .tracker import TrackerCfg, track_sequence

WEIGHT_FILES = {"u24": "u24_full.pt", "gms25": "gms25_full.pt", "b0": "b0_full.pt"}


def load_model(path, device):
    model = UNet(1, 24, 4, {"fg": 1})
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


def probability(model, img, cfg, device):
    tiles, shape = tile_outputs(model, img, cfg["tile"], cfg["stride"], 0, device=device, batch=cfg["batch"], heads=("fg",))
    return aggregate(tiles, shape, img.shape, cfg["tile"], "hann", "prob")["P"].astype(np.float32)


def list_frames(input_dir):
    files = []
    for p in Path(input_dir).glob("*.tif"):
        m = re.fullmatch(r"t(\d+)\.tif", p.name)
        if m:
            files.append((int(m.group(1)), len(m.group(1)), p))
    if not files:
        raise FileNotFoundError(f"no t*.tif frames in {input_dir}")
    files.sort()
    idx = [f[0] for f in files]
    if idx != list(range(len(idx))):
        raise ValueError("frame indices must be 0..N-1 without gaps")
    return files


def size_floor(prob_maps, cal):
    """Historical perception rule: floor = floor_train * min(1, estimated_typical_area / typical_train)."""
    est = area_weighted_median_area(prob_maps)
    r = float(min(1.0, est / cal["typical"])) if est else 1.0
    return float(cal["floor"] * r), est, r


def reconstruct(pu, floor, pm, calibration):
    """Historical v40.1 inputs.reconstruct with a marker map (Adaptive F2, marker-protected RAG E3)."""
    _, stages = post.run(pu, {"merge": "cal"}, floor, stages=True)
    labels = adaptive_extract(pm, pu > .5, calibration, stages["mk"] > 0)
    return run_oracle(pu, {}, floor, kind="region", tra=labels, pts=None, hybrid=True, project=0, merge="cal", protect=True)[0]


def foi_filter(labels, margin):
    """CTC field of interest: drop objects lying completely outside the FOI; objects crossing it keep their full mask."""
    if not margin:
        return labels
    inner = labels[margin:labels.shape[0] - margin, margin:labels.shape[1] - margin]
    keep = np.unique(inner)
    return np.where(np.isin(labels, keep[keep > 0]), labels, 0).astype(labels.dtype)


def compact_labels(labels):
    ids = np.unique(labels)
    ids = ids[ids > 0]
    lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    lut[ids] = np.arange(1, 1 + len(ids))
    return lut[labels]


def segment_frame(pu, pg, pm, img, floor, calibration):
    base = reconstruct(pu, floor, pm, calibration)
    out, meta = Frame(base, pu, pg, img).run("V12")
    return out, base, meta


def export(output_dir, masks, tracks, width):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in list(out.glob("mask*.tif")) + list(out.glob("res_track.txt")):
        old.unlink()
    for t, m in sorted(masks.items()):
        if m.size and int(m.max()) > np.iinfo(np.uint16).max:
            raise OverflowError("track label exceeds uint16")
        tifffile.imwrite(str(out / f"mask{t:0{width}d}.tif"), m.astype(np.uint16), compression="zlib")
    with open(out / "res_track.txt", "w", newline="\n") as f:
        for i in sorted(tracks):
            b, e, p = tracks[i]
            f.write(f"{i} {b} {e} {p}\n")


def run_sequence(input_dir, output_dir, bundle_dir, device=None, log=print, keep=None, overrides=None):
    bundle = Path(bundle_dir)
    cfg = json.loads((bundle / "config" / "release.json").read_text())
    cfg.update(overrides or {})
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        log("WARNING: CUDA not available, using the slow CPU path")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    files = list_frames(input_dir)
    width = files[0][1]
    timing = dict(load=0.0, neural={k: 0.0 for k in WEIGHT_FILES}, f2=0.0, v12=0.0, tracking=0.0, write=0.0, read=0.0)
    t0 = time.perf_counter()
    weights = cfg.get("weight_paths") or {k: str(bundle / "weights" / v) for k, v in WEIGHT_FILES.items()}
    nets = {k: load_model(weights[k], device) for k in WEIGHT_FILES}
    timing["load"] = time.perf_counter() - t0
    P = {k: {} for k in nets}
    imgs, shape = {}, None
    for t, _, path in files:
        a = time.perf_counter()
        raw = tifffile.imread(str(path))
        if raw.ndim != 2:
            raise ValueError(f"{path}: expected a 2D image")
        if shape is None:
            shape = raw.shape
        elif raw.shape != shape:
            raise ValueError(f"{path}: frame size differs within the sequence")
        imgs[t] = normalize(raw)
        timing["read"] += time.perf_counter() - a
        for k, net in nets.items():
            a = time.perf_counter()
            P[k][t] = probability(net, imgs[t], cfg, device)
            timing["neural"][k] += time.perf_counter() - a
    if cfg.get("fixed_floor") is not None:
        floor, est, r = float(cfg["fixed_floor"]), None, None
    else:
        floor, est, r = size_floor([P["u24"][t] for t, _, _ in files], cfg["size_floor"])
    log(f"size floor {floor:.1f} px (estimated typical area {est}, ratio {r})")
    frames, info = {}, []
    for t, _, _ in files:
        a = time.perf_counter()
        base = reconstruct(P["u24"][t], floor, P["b0"][t], cfg["adaptive_f2"])
        b = time.perf_counter()
        out, meta = Frame(base, P["u24"][t], P["gms25"][t], imgs[t]).run("V12")
        c = time.perf_counter()
        timing["f2"] += b - a
        timing["v12"] += c - b
        filtered = foi_filter(out, cfg["foi_margin"])
        info.append(dict(frame=t, objects=int(len(np.unique(out)) - 1), objects_after_foi=int(len(np.unique(filtered)) - 1)))
        frames[t] = filtered
        if keep is not None:
            keep[t] = dict(pu=P["u24"][t], pg=P["gms25"][t], pm=P["b0"][t], base=base, v12=out)
    a = time.perf_counter()
    compact = {t: compact_labels(v) for t, v in frames.items()}
    tracked, tracks, _ = track_sequence(compact, None, TrackerCfg())
    timing["tracking"] = time.perf_counter() - a
    a = time.perf_counter()
    export(output_dir, tracked, tracks, width)
    timing["write"] = time.perf_counter() - a
    timing["total"] = time.perf_counter() - t0
    log(f"{len(files)} frames, {len(tracks)} tracks, {timing['total']:.1f} s -> {output_dir}")
    return dict(n_frames=len(files), n_tracks=len(tracks), floor=floor, estimated_area=est, ratio=r, timing=timing, frames=info, device=device)
