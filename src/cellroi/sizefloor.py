"""Extracted verbatim from src/cellroi/adaptive.py."""
import numpy as np
from skimage.measure import label as cc_label, regionprops


def area_weighted_median_area(prob_maps, thr=0.5, min_area=150):
    """Area-weighted median component area over a set of probability maps (robust to many tiny false blobs)."""
    areas = []
    for p in prob_maps:
        lab = cc_label(p > thr, connectivity=2)
        areas += [r.area for r in regionprops(lab) if r.area >= min_area]
    if not areas:
        return None
    a = np.sort(np.array(areas, float))
    cw = np.cumsum(a) / a.sum()
    return float(a[np.searchsorted(cw, 0.5)])
