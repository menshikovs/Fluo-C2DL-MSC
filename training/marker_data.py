"""v24 training data of the Region Marker U-Net: Gold TRA regions of the TRAIN sequence as a binary target (TRA>0). Duck-types cellroi.data.SeqData(Multi) for cellroi_v7.sampler.make_batch_v7:
img (historical normalisation), targets[t] = (lab uint8 {0,1}, weight float32 = 1 everywhere: background means "no marker annotated", not "no cell"), inst_full[t] = TRA instance ids (uint16; warped per instance by the sampler, ids never interpolated), train_frames = all 48 frames.
No Gold/Silver SEG is read. The held-out sequence is never touched here."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from cellroi.ctc_io import load_sequence, read_tif
from cellroi.data import normalize
class SeqDataTRA:
    def __init__(self, seq):
        s = load_sequence(seq); self.seq = seq; self.frames = sorted(s.frames); self.raw = {t: read_tif(s.frames[t]) for t in self.frames}; self.img = {t: normalize(self.raw[t]) for t in self.frames}
        self.inst_full = {t: read_tif(s.gold_tra[t]).astype(np.uint16) for t in self.frames}; self.targets = {t: ((self.inst_full[t] > 0).astype(np.uint8), np.ones(self.inst_full[t].shape, np.float32)) for t in self.frames}; self.train_frames = list(self.frames)
