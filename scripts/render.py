"""Shared rendering for the segmentation and tracking figures."""
import cv2
import numpy as np

COLOURS = [(37, 125, 224), (244, 114, 48), (0, 184, 148), (242, 166, 0), (238, 127, 172), (0, 138, 23), (106, 76, 226), (236, 70, 71)]


def grey(image):
    lo, hi = np.percentile(image, (1, 99.5))
    g = (np.clip((image.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)
    return np.dstack([g] * 3)


def heat(probability):
    """white = 0, dark blue = 1"""
    p = np.clip(probability, 0, 1)[..., None]
    return (np.array([255, 255, 255]) * (1 - p) + np.array([13, 54, 110]) * p).astype(np.uint8)


def overlay(image, labels, ids=False, alpha=0.4):
    out = grey(image).astype(np.float32)
    for label in np.unique(labels)[1:]:
        colour = COLOURS[(int(label) - 1) % len(COLOURS)]
        mask = labels == label
        out[mask] = (1 - alpha) * out[mask] + alpha * np.array(colour)
    out = out.astype(np.uint8).copy()
    for label in np.unique(labels)[1:]:
        colour = COLOURS[(int(label) - 1) % len(COLOURS)]
        mask = (labels == label).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, colour, 2)
        if ids:
            ys, xs = np.nonzero(mask)
            position = (int(xs.mean()) - 8, int(ys.mean()) + 8)
            cv2.putText(out, str(int(label)), position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, str(int(label)), position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def panel_grid(rows, column_titles, width=300, banner=None):
    """rows: list of lists of RGB images of equal size -> one image with column titles and an optional banner."""
    cells = []
    for row in rows:
        resized = [cv2.resize(c, (width, round(c.shape[0] * width / c.shape[1])), interpolation=cv2.INTER_AREA) for c in row]
        cells.append(np.hstack([np.pad(c, ((3, 3), (3, 3), (0, 0)), constant_values=255) for c in resized]))
    header = np.full((34, cells[0].shape[1], 3), 255, np.uint8)
    for i, title in enumerate(column_titles):
        cv2.putText(header, title, (i * (width + 6) + 8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (25, 25, 25), 1, cv2.LINE_AA)
    parts = [header, *cells]
    if banner:
        strip = np.full((30, cells[0].shape[1], 3), 255, np.uint8)
        cv2.putText(strip, banner, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (25, 25, 25), 1, cv2.LINE_AA)
        parts.insert(0, strip)
    return np.vstack(parts)
