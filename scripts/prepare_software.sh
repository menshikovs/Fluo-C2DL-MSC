#!/bin/bash
# Create .venv (Python 3.12) and install Cell ROI with training, test and figure dependencies.
set -e
cd "$(dirname "$0")/.."
PY=$(command -v python3.12 || command -v python3)
[ -x .venv/bin/python ] && PY=.venv/bin/python
"$PY" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' || { echo "ERROR: Python 3.12 is required" >&2; exit 1; }
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip install --no-deps -e .
