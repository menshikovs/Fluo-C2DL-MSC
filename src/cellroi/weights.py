"""Identity of the released v1.0.0 weights and helpers to check them."""
from __future__ import annotations

import hashlib
from pathlib import Path

RELEASE_WEIGHTS = {
    "u24_full.pt": "c9a6d860b5667888b370ed40ee6942ef15548ebbe99d7d09a834e2e5b5ce52e0",
    "gms25_full.pt": "0f2690f00f7dbef750aaf325491a2ea499307bf66bbd2b2678478157b875ac81",
    "b0_full.pt": "bb7ccee914d89d40f75f93ca4fcda3b01e5ae0a69f1f625ee1d9b693cfb618af",
}
KEYS = {"u24": "u24_full.pt", "gms25": "gms25_full.pt", "b0": "b0_full.pt"}


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def locate(directory) -> dict[str, Path]:
    """Return {model key: path}; raise FileNotFoundError listing every missing file."""
    directory = Path(directory)
    missing = [name for name in KEYS.values() if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"missing weight file(s) in '{directory}': {', '.join(missing)}. "
            "See docs/weights.md (scripts/download_weights.py, or manual installation)."
        )
    return {key: directory / name for key, name in KEYS.items()}


def differing_from_release(paths: dict[str, Path]) -> list[str]:
    return [p.name for p in paths.values() if sha256_file(p) != RELEASE_WEIGHTS[p.name]]
