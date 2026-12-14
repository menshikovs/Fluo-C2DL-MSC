import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for part in ("src", "training", "scripts"):
    sys.path.insert(0, str(ROOT / part))
