# Cell ROI: Complementary Foreground Segmentation and Regional Marker-Guided Cell Tracking

Dataset: Fluo-C2DL-MSC (2D, fluorescence). Release: Cell ROI 1.0 — Fluo-C2DL-MSC Edition.

## Overview

```
raw frame t###.tif (uint16)
  -> per-frame normalisation  x = (raw - median) / max(P99.5 - median, 256)
  -> FULL-U24    foreground probability  Pu      (tiled)
  -> FULL-GMS25  foreground probability  Pg      (tiled)
  -> FULL-B0     region-marker probability Pm    (tiled)
  -> Adaptive F2 markers from Pm + marker-protected watershed / region merging on Pu
  -> V12 foreground completion using Pg (adds pixels to existing instances only)
  -> field-of-interest filter
  -> frame-to-frame tracking
  -> mask###.tif + res_track.txt
```

All three networks share one architecture: a 2D U-Net (1 input channel, widths 24/48/96/192/384, depth 4, GroupNorm, GELU, one output channel, 4,367,641 parameters). They differ only in training target and sampling.

## Inference

Tiles of 320 x 320 pixels, stride 160, probability averaging with a Hann window (floor 0.1), FP16 autocast on GPU, no test-time augmentation.

## Instance reconstruction (Adaptive F2)

1. Foreground is `Pu > 0.5`; connected components and a component-normalised Euclidean distance transform (EDT) are computed.
2. Marker regions are components of `Pm >= seed` (at least 30 px), grown by watershed inside `Pm >= low`. A region is kept if at least 100 px and at least half of it lies in the foreground, its mean and maximum marker probability reach the acceptance level, and it has local support (EDT at least 4 px or an EDT-derived seed).
3. Marker-controlled watershed on the negative EDT. Components without a network marker fall back to EDT-derived markers.
4. Adjacent regions are merged by a region-adjacency rule (neck width, boundary probability, depth, solidity); two network-marker instances are never merged.
5. Instances smaller than the size floor are removed (one third of the floor for instances touching the image border).

## V12 foreground completion

Pixels with `Pg > 0.5` that are background after step 5 are grouped into 4-connected components. Only components touching exactly one instance are considered. The median of `Pu` in a two-pixel strip of that instance next to the contact decides: if it is below 0.75 the whole component is accepted; otherwise only pixels with `(Pu + Pg)/2 > 0.5` are accepted. Accepted pixels must remain connected to the instance. V12 never creates, removes, merges or relabels instances.

## Field of interest

An instance with no pixel inside the field of interest (50 px inwards from every image border) is removed before tracking. Instances crossing the border of the field keep their full mask.

## Tracking

Online frame-to-frame assignment (Hungarian algorithm) with a cost combining mask IoU, centroid distance relative to cell size (with a constant-velocity prediction), area change and shape change (Hu moments, solidity). A lost track can be recovered for up to 3 frames. Because CTC requires a label to be present in every frame of its interval, a track recovered after a gap is split into a new track without a parent link. Division detection is disabled: the parent field of every track is 0.
