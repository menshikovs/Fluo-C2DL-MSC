"""Install the v1.0.0 weights.

usage: python scripts/download_weights.py [--dest weights] [--from-zip CellROI-1.0-Weights.zip]

Without --from-zip the archive is downloaded from the v1.0.0 GitHub release (available only once that
release is published). Archive and model checksums are verified; correct existing files are kept.
"""
import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cellroi.weights import RELEASE_WEIGHTS, sha256_file  # noqa: E402

URL = "https://github.com/menshikovs/Fluo-C2DL-MSC/releases/download/v1.0.0/CellROI-1.0-Weights.zip"
ARCHIVE_SHA256 = "6f86ecb8a44b9c81bea0b491c483dbd889b2adcfc64e4fc4832b8aa84abf50d1"


def installed(dest):
    return all((dest / n).is_file() and sha256_file(dest / n) == h for n, h in RELEASE_WEIGHTS.items())


def install_from_zip(archive, dest, archive_sha256=ARCHIVE_SHA256, expected=RELEASE_WEIGHTS):
    """Verify the archive and each model, then move the models into dest. Only the expected names are extracted."""
    if sha256_file(archive) != archive_sha256:
        raise ValueError(f"checksum mismatch for {archive}: refusing to use it")
    dest = Path(dest)
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as tmp:
        for name, digest in expected.items():
            data = z.read(name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"checksum mismatch for {name}: refusing to install")
            (Path(tmp) / name).write_bytes(data)
        dest.mkdir(parents=True, exist_ok=True)
        for name in expected:
            shutil.move(str(Path(tmp) / name), dest / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Install the Cell ROI v1.0.0 weights.")
    parser.add_argument("--dest", default="weights")
    parser.add_argument("--from-zip", help="use a local copy of the release archive")
    args = parser.parse_args(argv)
    dest = Path(args.dest)
    if installed(dest):
        print(f"verified weights already present in {dest}")
        return 0
    try:
        if args.from_zip:
            install_from_zip(args.from_zip, dest)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp) / "weights.zip"
                try:
                    urllib.request.urlretrieve(URL, target)
                except (urllib.error.URLError, OSError) as error:
                    print(f"ERROR: the release asset is not available ({error}). It exists only after the v1.0.0 "
                          "release is published; see docs/weights.md for manual installation.", file=sys.stderr)
                    return 2
                install_from_zip(target, dest)
    except (ValueError, KeyError, zipfile.BadZipFile, FileNotFoundError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"installed and verified in {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
