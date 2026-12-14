#!/usr/bin/env python3
"""Cell ROI 1.0 (Fluo-C2DL-MSC Edition) entry point:  python inference.py --input INPUT_SEQUENCE --output OUTPUT_SEQUENCE [--device cuda|cpu]"""
import argparse
import os
import sys
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cell ROI: segmentation and tracking for Fluo-C2DL-MSC")
    ap.add_argument("--input", required=True, help="directory with t000.tif, t001.tif, ...")
    ap.add_argument("--output", required=True, help="result directory (maskNNN.tif, res_track.txt)")
    ap.add_argument("--device", choices=["cuda", "cpu"], default=None)
    a = ap.parse_args(argv)
    if not os.path.isdir(a.input):
        print(f"ERROR: input directory not found: {a.input}", file=sys.stderr)
        return 2
    try:
        from cellroi.pipeline import run_sequence
        run_sequence(a.input, a.output, HERE, device=a.device)
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
