"""Render segmentation and tracking figures from a sequence you downloaded yourself.

usage: python scripts/visualize.py --input data/raw_train/Fluo-C2DL-MSC/01 --weights weights --out results/figures

The Cell Tracking Challenge forbids redistributing its images; keep these figures private unless you have permission.
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import render  # noqa: E402
from cellroi import pipeline, weights  # noqa: E402
from cellroi.inference import PACKAGE_DIR  # noqa: E402


def run(input_dir, weights_dir, result_dir, device=None):
    paths = {k: str(v) for k, v in weights.locate(weights_dir).items()}
    keep = {}
    pipeline.run_sequence(input_dir, result_dir, PACKAGE_DIR, device=device, keep=keep, overrides={"weight_paths": paths})
    return keep


def figures(input_dir, result_dir, keep, out, note, frames=None, crop=None):
    """segmentation_showcase.png, tracking_showcase.png and tracking_demo.gif for the given frames."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = {t: p for t, _, p in pipeline.list_frames(input_dir)}
    masks = {t: tifffile.imread(str(Path(result_dir) / f"mask{t:0{len(files[t].stem) - 1}d}.tif")) for t in files}
    images = {t: tifffile.imread(str(files[t])) for t in files}
    order = sorted(files)
    frames = frames or [order[len(order) // 4], order[3 * len(order) // 4]]
    window = crop or (slice(None), slice(None))
    rows = [[render.grey(images[t])[window], render.heat(keep[t]["pu"])[window], render.heat(keep[t]["pm"])[window],
             render.heat(keep[t]["pg"])[window], render.overlay(images[t], masks[t], ids=True)[window]] for t in frames]
    titles = ["Input", "Primary foreground", "Regional markers", "Complementary fg.", "Instances"]
    Image.fromarray(render.panel_grid(rows, titles, banner=note)).save(out / "segmentation_showcase.png", optimize=True)
    picks = [order[i] for i in np.linspace(0, len(order) - 1, 5).round().astype(int)]
    strip = [[render.overlay(images[t], masks[t], ids=True)[window] for t in picks]]
    Image.fromarray(render.panel_grid(strip, [f"frame {t}" for t in picks], banner=note)).save(out / "tracking_showcase.png", optimize=True)
    movie = [Image.fromarray(render.panel_grid([[render.overlay(images[t], masks[t], ids=True)[window]]], [f"frame {t}"], width=480, banner=note)) for t in order]
    movie[0].save(out / "tracking_demo.gif", save_all=True, append_images=movie[1:], duration=400, loop=0, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--weights", default="weights")
    parser.add_argument("--out", default="results/figures")
    parser.add_argument("--device", choices=["cuda", "cpu"])
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as result:
        keep = run(args.input, args.weights, result, args.device)
        figures(args.input, result, keep, args.out, "Cell ROI 1.0 predictions (private use)")
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
