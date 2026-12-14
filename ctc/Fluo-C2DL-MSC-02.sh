#!/bin/bash
# Cell ROI: segmentation and tracking of Fluo-C2DL-MSC sequence 02.
# Prerequisites: Linux x86_64, Python 3.12 available as python3, packages from requirements.txt, NVIDIA GPU recommended.
cd "$(dirname "$0")" || exit 1
exec python3 inference.py --input "../Fluo-C2DL-MSC/02" --output "../Fluo-C2DL-MSC/02_RES"
