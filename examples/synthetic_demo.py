"""Generate a synthetic sequence (procedural blobs, not microscopy data), run the released pipeline and draw figures.

usage: python examples/synthetic_demo.py --weights weights [--out results/synthetic] [--frames 12]

The result only demonstrates the software. It is no evidence of accuracy on real images.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import visualize  # noqa: E402

SHAPE = (640, 800)
CELLS = [  # centre (y, x), velocity per frame, semi-axes, angle in degrees, brightness
    ((170, 190), (5, 9), (62, 40), 20, 9000), ((420, 250), (-4, 8), (75, 34), -35, 7000),
    ((250, 560), (6, -5), (55, 48), 60, 11000), ((490, 600), (-5, -7), (68, 30), 10, 6000),
]


def make_sequence(directory, n_frames, seed=7):
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    protrusions = [[(rng.uniform(0, 2 * np.pi), rng.uniform(1.5, 2.3)) for _ in range(3)] for _ in CELLS]
    warp = [ndi.gaussian_filter(rng.standard_normal(SHAPE), 18) * 260 for _ in range(2)]
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]].astype(np.float32)
    for t in range(n_frames):
        signal = np.zeros(SHAPE, np.float32)
        for ((cy, cx), (vy, vx), (a, b), angle, level), arms in zip(CELLS, protrusions):
            y, x = cy + vy * t, cx + vx * t
            body = np.zeros(SHAPE, np.uint8)
            cv2.ellipse(body, (int(x), int(y)), (a, b), angle + 2 * t, 0, 360, 1, -1)
            for direction, length in arms:
                tip = (int(x + np.cos(direction) * a * length), int(y + np.sin(direction) * a * length))
                cv2.line(body, (int(x), int(y)), tip, 1, 9)
            soft = ndi.gaussian_filter(body.astype(np.float32), 3)
            core = np.exp(-(((xx - x) / a) ** 2 + ((yy - y) / b) ** 2))
            signal = np.maximum(signal, soft * level * (0.55 + 0.45 * core))
        signal = cv2.remap(signal, xx + warp[0].astype(np.float32), yy + warp[1].astype(np.float32), cv2.INTER_LINEAR)
        texture = 1 + 0.25 * ndi.gaussian_filter(rng.standard_normal(SHAPE), 3) * 3
        image = 1200 + signal * texture + rng.normal(0, 220, SHAPE)
        tifffile.imwrite(directory / f"t{t:03d}.tif", image.clip(0, 65535).astype(np.uint16))
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="weights")
    parser.add_argument("--out", default="results/synthetic")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--device", choices=["cuda", "cpu"])
    args = parser.parse_args()
    out = Path(args.out)
    source = make_sequence(out / "input", args.frames)
    keep = visualize.run(str(source), args.weights, str(out / "result"), args.device)
    visualize.figures(source, out / "result", keep, out / "figures", "SYNTHETIC demonstration data (procedurally generated, not microscopy)")
    print("figures written to", out / "figures")


if __name__ == "__main__":
    main()
