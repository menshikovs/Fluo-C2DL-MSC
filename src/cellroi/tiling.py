"""v15 inference tools (no training, weights untouched). Tile sets, weights (uniform / Hann / Gaussian, all with a positive floor), probability or logit averaging, Cartesian flow merging (spatial or spatial * p_fg), shifted grids.
The v14 tiled baseline I1 = tile 320, stride 160, Hann(floor 0.1), probability averaging, reflect-padded small images, last tile aligned to the edge."""
from __future__ import annotations
import numpy as np
import torch

FLOOR = 0.1


def origins(n, tile, stride, shift=0):
    """tile origins along one axis: regular grid (offset `shift`) + origin 0 + last origin n-tile (full coverage guaranteed)"""
    last = max(n - tile, 0); o = set(range(shift, last + 1, stride)); o.add(0); o.add(last); return sorted(o)


def tile_weight(tile, kind="hann", floor=FLOOR):
    if kind == "uniform": return np.ones((tile, tile), np.float32)
    if kind == "hann": h = np.hanning(tile + 2)[1:-1]; return (floor + (1 - floor) * np.outer(h, h)).astype(np.float32)
    if kind == "gauss": c = (tile - 1) / 2; g = np.exp(-0.5 * ((np.arange(tile) - c) / (tile / 6)) ** 2); return (floor + (1 - floor) * np.outer(g, g)).astype(np.float32)
    raise ValueError(kind)


def padded(img, tile):
    H, W = img.shape; ph, pw = max(tile - H, 0), max(tile - W, 0); return (np.pad(img, ((0, ph), (0, pw)), mode="reflect") if (ph or pw) else img)


@torch.no_grad()
def tile_outputs(model, img, tile=320, stride=160, shift=0, device="cuda", batch=8, heads=("fg", "flow")):
    """forward all tiles of one grid. returns (list of (y0, x0, {head: array (C,T,T)}), padded shape)"""
    model.eval(); im = padded(img, tile); Hp, Wp = im.shape; org = [(y, x) for y in origins(Hp, tile, stride, shift) for x in origins(Wp, tile, stride, shift)]; out = []
    for k in range(0, len(org), batch):
        ch = org[k:k + batch]; xb = torch.from_numpy(np.stack([im[y:y + tile, x:x + tile][None] for y, x in ch]).astype(np.float32)).to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"): o = model(xb)
        o = {h: v.float().cpu().numpy() for h, v in o.items() if h in heads}
        for i, (y, x) in enumerate(ch): out.append((y, x, {h: o[h][i] for h in o}))
    return out, (Hp, Wp)


def aggregate(tiles, shape, hw, tile, weight="hann", mode="prob", flow_weight="spatial", with_stats=False):
    """blend tile outputs into one full-frame fg probability map (and flow map if present). mode prob: mean of sigmoid(logit); logit: sigmoid(mean logit). flow_weight: spatial | spatial_pfg.
    returns dict(P, flow (2,H,W) or None, wsum, count, disagree (max-min tile probability over overlaps), flow_stats)."""
    Hp, Wp = shape; H, W = hw; w = tile_weight(tile, weight); acc = np.zeros((Hp, Wp), np.float64); ws = np.zeros((Hp, Wp), np.float64); cnt = np.zeros((Hp, Wp), np.int32)
    has_flow = "flow" in tiles[0][2]; fa = np.zeros((2, Hp, Wp), np.float64) if has_flow else None; fw = np.zeros((Hp, Wp), np.float64) if has_flow else None
    mx = np.full((Hp, Wp), -1.0, np.float32); mn = np.full((Hp, Wp), 2.0, np.float32)
    for y, x, o in tiles:
        sl = (slice(y, y + tile), slice(x, x + tile)); lg = o["fg"][0]; p = 1 / (1 + np.exp(-lg)); acc[sl] += w * (p if mode == "prob" else lg); ws[sl] += w; cnt[sl] += 1; mx[sl] = np.maximum(mx[sl], p); mn[sl] = np.minimum(mn[sl], p)
        if has_flow:
            fwt = w * p if flow_weight == "spatial_pfg" else w; fa[:, y:y + tile, x:x + tile] += fwt[None] * o["flow"]; fw[sl] += fwt
    assert (ws > 0).all(), "uncovered pixels"
    a = acc / ws; P = (a if mode == "prob" else 1 / (1 + np.exp(-a))).astype(np.float32)
    res = dict(P=P[:H, :W], count=cnt[:H, :W], disagree=(mx - mn)[:H, :W], wsum=ws[:H, :W], flow=None)
    if has_flow:
        # fallback for (near) zero flow weight: spatial-weight average of the tile flows
        fb = np.zeros((2, Hp, Wp), np.float64)
        if flow_weight == "spatial_pfg":
            for y, x, o in tiles: fb[:, y:y + tile, x:x + tile] += w[None] * o["flow"]
            fb /= ws[None]
        ok = fw > 1e-6; F = np.where(ok[None], fa / np.maximum(fw, 1e-12)[None], fb if flow_weight == "spatial_pfg" else 0.0); res["flow"] = F[:, :H, :W].astype(np.float32); res["flow_fallback_share"] = float((~ok)[:H, :W].mean())
        assert np.isfinite(res["flow"]).all()
    return res


def full_frame(model, img, device="cuda"):
    """I0: whole frame, reflect padding to a multiple of 16 (done inside the model), same autocast as tiles. returns {head: (C,H,W)}"""
    model.eval()
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16): o = model(torch.from_numpy(img)[None, None].to(device))
    return {h: v.float()[0].cpu().numpy() for h, v in o.items()}


def merge_grids(P_a, P_b): return ((P_a + P_b) / 2).astype(np.float32)


def overlap_stats(tile, stride, n):
    """actual overlap distribution (fraction of each tile overlapped by neighbours along one axis)"""
    o = origins(n, tile, stride); gaps = np.diff(o); return dict(n_tiles_axis=len(o), min_step=int(gaps.min()) if len(gaps) else 0, max_step=int(gaps.max()) if len(gaps) else 0, nominal=1 - stride / tile, min_overlap=float(1 - gaps.max() / tile) if len(gaps) else 0.0, max_overlap=float(1 - gaps.min() / tile) if len(gaps) else 0.0)
