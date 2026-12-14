"""Extracted verbatim from src/cellroi/data.py."""
import numpy as np


def normalize(raw: np.ndarray) -> np.ndarray:
    """Per-frame controlled normalisation of a native uint16 frame -> float32.
    x = (raw - median) / (p99.5 - median).  Median ~ background (cells cover ~5 % of pixels).
    No clipping, no quantisation; original file is never modified. Compensates the
    strong intensity drift between frames (p99 36k -> 17k observed in seq 02)."""
    a = raw.astype(np.float32)
    bg = float(np.median(a))
    hi = float(np.percentile(a, 99.5))
    scale = max(hi - bg, 256.0)  # at least one 8-bit level of the 16-bit container
    return (a - bg) / scale
