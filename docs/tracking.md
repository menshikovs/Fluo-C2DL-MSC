# Tracking

Frame-to-frame assignment with the Hungarian algorithm. The cost of linking a track to a detection combines:

| Term | Weight |
|---|---|
| 1 - mask IoU | 1.0 |
| centroid distance relative to cell size (with constant-velocity prediction) | 1.0 |
| absolute log area ratio | 0.5 |
| shape difference (Hu moments, solidity) | 0.3 |

Links are gated at 1.6 equivalent diameters and refused above a cost of 2.2. A lost track stays available for up to 3 frames.

Output convention: a label must appear in every frame of its interval. A track recovered after a gap is therefore split into a new label. No mask is interpolated.

**Division detection is disabled.** The parent field of every track record is 0, and a reappearing cell is not linked to its earlier track.
