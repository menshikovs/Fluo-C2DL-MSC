"""Cell Tracking Challenge I/O. Images are never rescaled on load (native dtype)."""
from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import tifffile

DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw_train" / "Fluo-C2DL-MSC"


def read_tif(p) -> np.ndarray:
    return tifffile.imread(str(p))


def _idx(p: Path) -> int:
    return int(re.search(r"(\d+)\.tif$", p.name).group(1))


@dataclass
class Sequence:
    root: Path
    seq: str

    @property
    def image_dir(self): return self.root / self.seq
    @property
    def frames(self) -> dict[int, Path]:
        return {_idx(p): p for p in sorted(self.image_dir.glob("t*.tif"))}
    @property
    def gold_seg(self) -> dict[int, Path]:
        return {_idx(p): p for p in sorted((self.root / f"{self.seq}_GT/SEG").glob("man_seg*.tif"))}
    @property
    def gold_tra(self) -> dict[int, Path]:
        return {_idx(p): p for p in sorted((self.root / f"{self.seq}_GT/TRA").glob("man_track*.tif"))}
    @property
    def silver_seg(self) -> dict[int, Path]:
        return {_idx(p): p for p in sorted((self.root / f"{self.seq}_ST/SEG").glob("man_seg*.tif"))}
    @property
    def err_seg(self) -> dict[int, Path]:
        return {_idx(p): p for p in sorted((self.root / f"{self.seq}_ERR_SEG").glob("mask*.tif"))}
    @property
    def track_file(self) -> Path: return self.root / f"{self.seq}_GT/TRA/man_track.txt"

    def lineage(self) -> dict[int, tuple[int, int, int]]:
        """{track_id: (first_frame, last_frame, parent_id)} from man_track.txt."""
        out = {}
        for line in self.track_file.read_text().split("\n"):
            if line.strip():
                i, b, e, par = map(int, line.split())
                out[i] = (b, e, par)
        return out


def load_sequence(seq: str, root: Path = DATA_ROOT) -> Sequence:
    return Sequence(Path(root), seq)


def seg_to_track_ids(seg: np.ndarray, tra: np.ndarray) -> dict[int, int]:
    """Map SEG labels to TRA (track) ids by majority overlap with TRA markers.

    In CTC gold SEG labels are NOT guaranteed to equal track ids (observed here:
    SEG labels 1..8 vs track ids 1,3,4,6,...). Returns {seg_label: track_id}; labels
    without any overlapping marker are omitted (never guessed).
    """
    out = {}
    for lab in np.unique(seg):
        if lab == 0: continue
        ids, cnt = np.unique(tra[seg == lab], return_counts=True)
        m = ids > 0
        if m.any():
            out[int(lab)] = int(ids[m][np.argmax(cnt[m])])
    return out


def write_ctc_result(out_dir, frames_masks: dict[int, np.ndarray], tracks: dict[int, tuple[int, int, int]]):
    """Official CTC result format: mask%03d.tif (uint16, object id per pixel) + res_track.txt."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for t, m in frames_masks.items():
        tifffile.imwrite(str(out_dir / f"mask{t:03d}.tif"), m.astype(np.uint16), compression="zlib")
    with open(out_dir / "res_track.txt", "w", newline="\n") as f:
        for i in sorted(tracks):
            b, e, p = tracks[i]
            f.write(f"{i} {b} {e} {p}\n")
