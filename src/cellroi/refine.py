"""Annotation-free, deterministic v40.1 refinement of frozen label images."""
from collections import defaultdict
from functools import cached_property
from heapq import heappop, heappush
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .fcir import X4, components_adjacent


Y, X = np.mgrid[-8:9, -8:9]
DISK = (Y ** 2 + X ** 2) <= 64
DY, DX = Y[DISK], X[DISK]


def image_gate(labels, image, rows, cols, owner, boundary=None):
    q25 = np.zeros(len(rows), dtype=bool)
    q50 = q25.copy()
    support = q25.copy()
    for start in range(0, len(rows), 2048):
        sl = slice(start, start + 2048)
        iy = rows[sl, None] + DY
        ix = cols[sl, None] + DX
        inside = (iy >= 0) & (ix >= 0) & (iy < labels.shape[0]) & (ix < labels.shape[1])
        iy = np.clip(iy, 0, labels.shape[0] - 1)
        ix = np.clip(ix, 0, labels.shape[1] - 1)
        reference = inside & (labels[iy, ix] == owner)
        if boundary is not None:
            reference &= boundary[iy, ix]
        n = reference.sum(axis=1)
        support[sl] = n > 0
        values = np.sort(np.where(reference, image[iy, ix], np.inf), axis=1)
        measured = image[rows[sl], cols[sl]]
        for q, result in ((.25, q25), (.50, q50)):
            rank = np.maximum(0, n - 1) * q
            lower = rank.astype(int)
            upper = np.ceil(rank).astype(int)
            lo, hi = values[np.arange(len(n)), lower], values[np.arange(len(n)), upper]
            lo = np.where(n, lo, 0)
            hi = np.where(n, hi, 0)
            result[sl] = (n > 0) & (measured >= lo + (hi - lo) * (rank - lower))
    return q25, q50, support


def connected(mask, original):
    seeds = mask & ndi.binary_dilation(original, structure=X4)
    return ndi.binary_propagation(seeds, structure=X4, mask=mask)


def grow(labels, *, radius=None, total=None, budgets=None):
    """Resolve graph distance and ties first, then accept connected raster-order pixels."""
    if radius == 0 or total == 0 or budgets == {}:
        return labels.copy()
    h, w = labels.shape
    owners = labels.astype(np.int32, copy=False)
    border = (owners > 0) & ndi.binary_dilation(owners == 0, structure=X4)
    y, x = np.where(border)
    active_y, active_x, active_owner = y, x, owners[y, x]
    visited = owners != 0
    out = labels.copy()
    selected = 0
    remaining = None if budgets is None else budgets.copy()
    layer = 0
    while len(active_y) and (radius is None or layer < radius):
        layer += 1
        yy = (active_y[:, None] + np.array([-1, 0, 0, 1])).ravel()
        xx = (active_x[:, None] + np.array([0, -1, 1, 0])).ravel()
        ll = np.repeat(active_owner, 4)
        ok = (yy >= 0) & (xx >= 0) & (yy < h) & (xx < w)
        yy, xx, ll = yy[ok], xx[ok], ll[ok]
        ok = ~visited[yy, xx]
        destinations, ll = yy[ok] * w + xx[ok], ll[ok]
        if not len(destinations):
            break
        order = np.argsort(destinations, kind="stable")
        pts, first = np.unique(destinations[order], return_index=True)
        low = np.minimum.reduceat(ll[order], first)
        high = np.maximum.reduceat(ll[order], first)
        active_y, active_x = np.divmod(pts, w)
        active_owner = np.where((low == high) & (low > 0), low, -1)
        visited[active_y, active_x] = True
        can_accept = active_owner > 0
        if remaining is not None:
            accepted = np.zeros(len(pts), dtype=bool)
            for label, budget in remaining.items():
                if budget <= 0:
                    continue
                idx = np.flatnonzero(active_owner == label)
                chosen = idx[:budget]
                accepted[chosen] = True
                remaining[label] -= len(chosen)
            can_accept &= accepted
        accepted = np.flatnonzero(can_accept)
        if total is not None:
            accepted = accepted[:total - selected]
        out[active_y[accepted], active_x[accepted]] = active_owner[accepted]
        selected += len(accepted)
        # A partially selected layer consumes the budget. A label with remaining
        # budget always accepted all earlier unique nearest pixels for that label.
        if (total is not None and selected == total) or (
            remaining is not None and not any(remaining.values())
        ):
            break
    return out


class Components:
    def __init__(self, labels, pg):
        self.cc, components = components_adjacent(labels, (pg > .5) & (labels == 0))
        self.eligible = [(i, s, adj[0]) for i, s, adj in components if len(adj) == 1]
        self.f4 = labels.copy()
        for cid, sl, owner in self.eligible:
            self.f4[sl][self.cc[sl] == cid] = owner


def prepare(labels, pg):
    return Components(labels, pg)


class Frame:
    def __init__(self, labels, pu=None, pg=None, image=None):
        self.labels, self.pu, self.pg, self.image = labels, pu, pg, image
        self.trees = {}

    @cached_property
    def components(self):
        return prepare(self.labels, self.pg)

    @cached_property
    def pieces(self):
        return [
            (sl, owner, self.components.cc[sl] == cid, self.labels[sl] == owner)
            for cid, sl, owner in self.components.eligible
        ]

    @cached_property
    def points(self):
        result = []
        for sl, owner, mask, original in self.pieces:
            rows, cols = np.where(mask)
            result.append((rows, cols, rows + sl[0].start, cols + sl[1].start))
        return result

    @cached_property
    def distances(self):
        result = []
        for (_, owner, _, _), (_, _, y, x) in zip(self.pieces, self.points):
            if owner not in self.trees:
                self.trees[owner] = cKDTree(np.column_stack(np.where(self.labels == owner)))
            result.append(self.trees[owner].query(np.column_stack((y, x)))[0])
        return result

    @cached_property
    def boundary_band(self):
        boundary = np.zeros(self.labels.shape, dtype=bool)
        for owner in set(p[1] for p in self.pieces):
            mask = self.labels == owner
            boundary |= mask & ~ndi.binary_erosion(mask, structure=X4, iterations=2)
        return boundary

    @cached_property
    def image_decisions(self):
        return [
            image_gate(self.labels, self.image, y, x, owner, self.boundary_band)
            for (_, owner, _, _), (_, _, y, x) in zip(self.pieces, self.points)
        ]

    def relative_budget(self):
        area = np.bincount(self.labels.ravel())
        paths = defaultdict(dict)
        frontiers = defaultdict(list)
        w = self.labels.shape[1]
        for (sl, owner, _, original), (r, c, y, x), distances in zip(
            self.pieces, self.points, self.distances
        ):
            priorities = list(zip(-self.pg[y, x], distances, y * w + x))
            start = ndi.binary_dilation(original, structure=X4)[r, c]
            for priority, contact in zip(priorities, start):
                paths[owner][priority[2]] = priority
                if contact:
                    heappush(frontiers[owner], priority)
        out = self.labels.copy()
        for owner, frontier in frontiers.items():
            path = paths[owner]
            n = area[owner] // 20
            while frontier and n > 0:
                _, _, flat = heappop(frontier)
                if path.pop(flat, None) is None:
                    continue
                y, x = divmod(flat, w)
                out[y, x] = owner
                n -= 1
                neighbors = [flat - w, flat + w]
                if x:
                    neighbors.append(flat - 1)
                if x < w - 1:
                    neighbors.append(flat + 1)
                for next_flat in neighbors:
                    if next_flat in path:
                        heappush(frontier, path[next_flat])
        return out

    def run(self, variant):
        if variant in ("V15", "V16"):
            return grow(self.labels, radius=int(variant[-1]) - 4), {}
        if variant == "V01":
            return self.components.f4, {}
        if variant == "V11":
            return self.relative_budget(), {}
        if variant in ("D1", "D2"):
            add = self.components.f4[self.labels == 0]
            unique, cnt = np.unique(add[add > 0], return_counts=True)
            request = int(cnt.sum())
            output = (grow(self.labels, total=request) if variant == "D1"
                      else grow(self.labels, budgets=dict(zip(unique, cnt))))
            shortfall = request - int(np.count_nonzero(output[self.labels == 0]))
            return output, {"budget_requested": request, "budget_shortfall": shortfall}

        meta = defaultdict(int)
        out = self.labels.copy()
        for i, ((sl, owner, mask, original), (r, c, y, x)) in enumerate(zip(self.pieces, self.points)):
            keep = np.ones(len(r), dtype=bool)
            pmean = None
            branch = None
            if variant in ("V02", "V03", "V12", "V13"):
                pmean = self.pu[y, x] * .5 + self.pg[y, x] * .5
            if variant in ("V02", "V03", "V13"):
                keep &= pmean > (.55 if variant == "V03" else .50)
            if variant in ("V04", "V05"):
                keep &= self.pg[y, x] > (.65 if variant == "V04" else .80)
            if variant in ("V06", "V07", "V08", "V13", "V14"):
                threshold = {"V06": 2, "V07": 4, "V08": 8, "V13": 4, "V14": 8}[variant]
                keep &= self.distances[i] <= threshold
            if variant in ("V09", "V10", "V14"):
                q25, q50, support = self.image_decisions[i]
                keep &= q50 if variant == "V10" else q25
                meta["missing_image_support"] += int(np.count_nonzero(~support))
            if variant == "V12":
                # The component crop has one pixel of margin. Expand it before
                # taking the second inward step so the strip is never truncated.
                wider = tuple(slice(max(0, a.start - 1), a.stop + 1) for a in sl)
                contact = np.zeros(self.labels[wider].shape, dtype=bool)
                contact[y - wider[0].start, x - wider[1].start] = True
                frozen_owner = self.labels[wider] == owner
                inner = ndi.binary_dilation(contact, structure=X4) & frozen_owner
                strip = ndi.binary_dilation(inner, structure=X4) & frozen_owner
                confidence = float(np.median(self.pu[wider][strip])) if strip.any() else None
                branch = "low" if confidence is not None and confidence < .75 else "mean"
                if branch == "mean":
                    keep &= pmean > .50
                meta[f"adaptive_{branch}_components"] += 1
                if confidence is not None:
                    bin_start = min(9, int(confidence * 10))
                    meta[f"adaptive_confidence_bin_{bin_start}"] += 1
            candidate = np.zeros_like(mask)
            candidate[r[keep], c[keep]] = True
            accepted = connected(candidate, original)
            out[sl][accepted] = owner
            if branch:
                meta[f"adaptive_{branch}_pixels"] += int(accepted.sum())
        return out, dict(meta)
