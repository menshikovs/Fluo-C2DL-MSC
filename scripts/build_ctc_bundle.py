"""Assemble the self-contained Cell Tracking Challenge software folder (SW/) from this repository.

usage: python scripts/build_ctc_bundle.py --weights weights --out dist/SW
The code files are byte-identical to the software of the v1.0.0 submission.
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cellroi import weights as W  # noqa: E402

RUNTIME = ["__init__", "fcir", "fusion", "normalize", "pipeline", "post", "recon_oracle", "refine",
           "sizefloor", "tiling", "tracker", "unet"]


def build(out, weights_dir=None):
    out = Path(out)
    if out.exists():
        raise SystemExit(f"output already exists: {out}")
    shutil.copytree(ROOT / "ctc", out)
    (out / "cellroi").mkdir()
    for name in RUNTIME:
        shutil.copyfile(ROOT / "src" / "cellroi" / f"{name}.py", out / "cellroi" / f"{name}.py")
    (out / "config").mkdir()
    shutil.copyfile(ROOT / "src" / "cellroi" / "config" / "release.json", out / "config" / "release.json")
    if weights_dir is not None:
        (out / "weights").mkdir()
        for path in W.locate(weights_dir).values():
            shutil.copyfile(path, out / "weights" / path.name)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", help="directory with the three .pt files (omit to build without weights)")
    parser.add_argument("--out", default=str(ROOT / "dist" / "SW"))
    args = parser.parse_args()
    print("built", build(args.out, args.weights))
