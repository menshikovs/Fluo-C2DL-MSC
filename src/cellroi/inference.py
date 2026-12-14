"""Command-line inference:  python -m cellroi.inference --input SEQUENCE --output RESULTS --weights DIR

A thin wrapper around the frozen pipeline (cellroi.pipeline.run_sequence). It only resolves paths.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m cellroi.inference",
                                     description="Cell ROI segmentation and tracking (Fluo-C2DL-MSC).")
    parser.add_argument("--input", required=True, help="directory with t000.tif, t001.tif, ...")
    parser.add_argument("--output", required=True, help="result directory (mask000.tif, ..., res_track.txt)")
    parser.add_argument("--weights", default="weights", help="directory with the three .pt files (default: ./weights)")
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None, help="default: cuda if available")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # must be set before CUDA is used
    if not Path(args.input).is_dir():
        print(f"ERROR: input directory not found: {args.input}", file=sys.stderr)
        return 2
    from cellroi import weights as W

    try:
        paths = W.locate(args.weights)
    except FileNotFoundError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 3
    changed = W.differing_from_release(paths)
    if changed:
        print(f"WARNING: not the released v1.0.0 weights: {', '.join(changed)}", file=sys.stderr)
    try:
        from cellroi.pipeline import run_sequence

        run_sequence(args.input, args.output, PACKAGE_DIR, device=args.device,
                     overrides={"weight_paths": {key: str(path) for key, path in paths.items()}})
    except Exception as error:  # report and propagate a non-zero exit code
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
