"""Check the training data layout and write the combined manifest of both sequences.

usage: python training/prepare_data.py [--out runs/train_data_manifest.json]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cellroi.ctc_io import DATA_ROOT, load_sequence, read_tif  # noqa: E402
from cellroi.weights import sha256_file  # noqa: E402


def build_manifest():
    manifest = dict(dataset="Fluo-C2DL-MSC official training set", sequences={}, total_frames=0)
    for name in ("01", "02"):
        sequence = load_sequence(name)
        if not sequence.frames:
            raise SystemExit(f"no frames found in {sequence.image_dir}; see data/README.md")
        frames = []
        for t, path in sorted(sequence.frames.items()):
            shape = read_tif(path).shape
            entry = dict(id=f"{name}_{t:03d}", sequence=name, frame=int(t), shape=list(shape))
            for key, table in (("raw", sequence.frames), ("gold_seg", sequence.gold_seg),
                               ("silver_seg", sequence.silver_seg), ("gold_tra", sequence.gold_tra)):
                if t in table:
                    assert read_tif(table[t]).shape == shape, f"size mismatch: {table[t]}"
                    entry[key] = dict(path=Path(table[t]).relative_to(DATA_ROOT).as_posix(), sha256=sha256_file(table[t]))
            if "gold_tra" not in entry:
                raise SystemExit(f"missing tracking annotation for frame {name}_{t:03d}")
            frames.append(entry)
        manifest["sequences"][name] = dict(n_frames=len(frames), n_gold_seg=sum("gold_seg" in f for f in frames),
                                           n_silver_seg=sum("silver_seg" in f for f in frames), frames=frames)
        manifest["total_frames"] += len(frames)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "runs" / "train_data_manifest.json"))
    args = parser.parse_args()
    result = build_manifest()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print({k: {x: y for x, y in v.items() if x != "frames"} for k, v in result["sequences"].items()},
          "total frames:", result["total_frames"])
