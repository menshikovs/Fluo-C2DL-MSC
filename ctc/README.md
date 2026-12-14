# Cell ROI 1.0 — Fluo-C2DL-MSC Edition: command-line software

Segmentation and tracking for Fluo-C2DL-MSC (regular Cell Tracking Benchmark submission).

## Requirements

* Windows 10/11 x64 (tested), or Linux x86_64 (shell scripts provided, not tested)
* Python 3.12
* NVIDIA GPU with CUDA 12.8 capable driver (tested: RTX 5070 Laptop, 8 GB). Without a GPU a slow CPU path is used.

## Installation

```
python -m venv venv
venv\Scripts\activate            (Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Installation needs network access once. Inference needs no network and downloads nothing.

## Running

Place the sequences in `../Fluo-C2DL-MSC/01` and `../Fluo-C2DL-MSC/02` relative to this folder, then run:

```
Fluo-C2DL-MSC-01.bat     (Linux: bash Fluo-C2DL-MSC-01.sh)
Fluo-C2DL-MSC-02.bat     (Linux: bash Fluo-C2DL-MSC-02.sh)
```

or, for any location: `python inference.py --input INPUT_SEQUENCE --output OUTPUT_SEQUENCE`.

## Input and output

Input: 2D 16-bit TIFF frames `t000.tif ...` numbered from 0 without gaps. Output: `mask000.tif ...` (uint16, same size) and `res_track.txt` (lines `L B E P`). Existing `mask*.tif` and `res_track.txt` in the output folder are replaced. The exit code is non-zero on error.

## Troubleshooting

* "No module named ...": the environment with the installed requirements is not active.
* CUDA out of memory: close other GPU applications.
* "CUDA not available": check the driver; the CPU path works but is slow.

## Contents

`inference.py`, `cellroi/` (inference code), `config/release.json`, `weights/` (three networks). See ALGORITHM_DESCRIPTION.md and PARAMETER_CONFIGURATION.md.
