"""Independent structural validator of a CTC result folder (own checks; NOT the official CTC submission validator).
usage: validate_results.py INPUT_SEQUENCE RESULT_DIR [--foi 50]"""
import json, re, sys
from pathlib import Path
import numpy as np, tifffile

def validate(input_dir, result_dir, foi=50):
    inp = {int(m.group(1)): (p, len(m.group(1))) for p in Path(input_dir).glob("t*.tif") if (m := re.fullmatch(r"t(\d+)\.tif", p.name))}
    out = Path(result_dir); errors = []; err = errors.append
    width = inp[min(inp)][1]; expected = {f"mask{t:0{width}d}.tif" for t in inp} | {"res_track.txt"}; found = {p.name for p in out.iterdir()}
    for n in sorted(expected - found): err(f"missing file {n}")
    for n in sorted(found - expected): err(f"unexpected file {n}")
    records = {}
    for ln, line in enumerate((out / "res_track.txt").read_text().splitlines(), 1):
        f = line.split()
        if len(f) != 4 or not all(x.isdigit() for x in f): err(f"res_track line {ln}: not 'L B E P'"); continue
        i, b, e, p = map(int, f)
        if i in records: err(f"duplicate track {i}")
        if i < 1 or i > 65535: err(f"track id {i} out of range")
        if b > e or b not in inp or e not in inp: err(f"track {i}: bad interval {b}-{e}")
        records[i] = (b, e, p)
    for i, (b, e, p) in records.items():
        if p and p not in records: err(f"track {i}: unknown parent {p}")
        elif p and records[p][1] >= b: err(f"track {i}: parent {p} ends at {records[p][1]}, child begins at {b}")
    seen = {i: [] for i in records}; n_objects = 0
    for t in sorted(inp):
        path = out / f"mask{t:0{width}d}.tif"
        if not path.exists(): continue
        m = tifffile.imread(str(path)); shape = tifffile.imread(str(inp[t][0])).shape
        if m.dtype != np.uint16: err(f"{path.name}: dtype {m.dtype}")
        if m.shape != shape: err(f"{path.name}: shape {m.shape} != {shape}"); continue
        ids = np.unique(m); ids = ids[ids > 0]; n_objects += len(ids)
        inside = set(np.unique(m[foi:m.shape[0] - foi, foi:m.shape[1] - foi]).tolist()) if foi else None
        for i in ids.tolist():
            if i not in records: err(f"{path.name}: label {i} has no lineage record"); continue
            seen[i].append(t)
            if foi and i not in inside: err(f"{path.name}: object {i} lies completely outside the field of interest")
    for i, (b, e, _) in records.items():
        if seen[i] != list(range(b, e + 1)): err(f"track {i}: record {b}-{e} but present in frames {seen[i][:5]}... ({len(seen[i])} frames)")
    return dict(ok=not errors, n_frames=len(inp), n_tracks=len(records), n_objects=n_objects, n_divisions=len({p for _, _, p in records.values() if p}), errors=errors[:50], n_errors=len(errors))

if __name__ == "__main__":
    foi = int(sys.argv[sys.argv.index("--foi") + 1]) if "--foi" in sys.argv else 50
    r = validate(sys.argv[1], sys.argv[2], foi); print(json.dumps(r, indent=1)); sys.exit(0 if r["ok"] else 1)
