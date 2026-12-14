# Method

Cell ROI segments and tracks fluorescent cells in the 2D+t sequences of Fluo-C2DL-MSC. Cells in this dataset are large, irregular and have thin, weakly stained protrusions. The pipeline separates three questions and combines the answers with fixed rules:

1. Which pixels are cell? (primary foreground, U24; complementary foreground, GMS25)
2. Where is one cell distinct from its neighbour? (regional markers, B0)
3. Which instance in the next frame is the same cell? (tracker)

| Stage | Input | Output | Details |
|---|---|---|---|
| Normalisation | 16-bit frame | float image | [reconstruction.md](reconstruction.md) |
| Three U-Nets | float image | Pu, Pg, Pm | [architecture.md](architecture.md) |
| Adaptive F2 | Pu, Pm | instances | [reconstruction.md](reconstruction.md) |
| V12 | instances, Pu, Pg | extended instances | [reconstruction.md](reconstruction.md) |
| Field-of-interest filter | instances | instances | [reconstruction.md](reconstruction.md) |
| Tracking and export | instances | masks, track records | [tracking.md](tracking.md) |

The individual building blocks (U-Net, Hann-blended tiling, marker-controlled watershed, region-adjacency merging, assignment-based tracking) are established techniques. The project has not carried out a literature analysis that would support a novelty claim for their combination.
