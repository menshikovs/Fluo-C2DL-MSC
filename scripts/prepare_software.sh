#!/bin/bash
# Create .venv (Python 3.12) and install Cell ROI with training, test and figure dependencies.
set -e
cd "$(dirname "$0")/.."
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
pip install --no-deps -e .
