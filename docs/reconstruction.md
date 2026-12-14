# Inference and instance reconstruction

Constants: [`src/cellroi/config/release.json`](../src/cellroi/config/release.json).

## Normalisation
Per frame: `x = (raw - median) / max(P99.5 - median, 256)`, no clipping. Frames keep their native resolution.

## Tiled prediction
Tiles of 320 x 320 pixels, stride 160, probabilities averaged with a Hann window (floor 0.1), FP16 autocast on GPU, no test-time augmentation.

## Adaptive F2
1. Foreground is `Pu > 0.5`. Connected components and a per-component normalised Euclidean distance transform (EDT) are computed.
2. Seeds are components of `Pm >= 0.575` of at least 30 px; they grow by watershed inside `Pm >= 0.35`.
3. A marker region is accepted if at least 100 px and at least half of it lie in the foreground, its mean marker probability is at least 0.70, its maximum at least 0.85, and the foreground inside it has an EDT of at least 4 px or overlaps an EDT-derived seed.
4. Marker-controlled watershed on the negative EDT; foreground components without a network marker use EDT-derived markers.
5. Adjacent regions merge only if neck width, boundary probability, depth and solidity rules all hold (0.70, 0.90, 0.15, 0.40). Two network-marker instances are never merged.
6. Regions under 60 px are not formed; instances below the size floor are removed (a third of the floor for instances touching the image border).

The module name `recon_oracle.py` is historical (it was first written for diagnostics with annotation markers). In this release it receives network markers only; inference reads no annotations.

## Size floor
`floor = 1265.08 x min(1, A / 11239)`, where `A` is the area-weighted median area of the components of `Pu > 0.5` (at least 150 px) over the whole input sequence. The floor therefore depends on all frames of a sequence.

## V12 complementary expansion
Candidate pixels have `Pg > 0.5` and belong to no instance. Only 4-connected candidate components that touch exactly one instance are considered. In a two-pixel strip of that instance next to the contact, the median of `Pu` is computed:

* median below 0.75: the whole component is added;
* otherwise: only pixels with `(Pu + Pg) / 2 > 0.5` are added.

Added pixels must stay connected to the instance. V12 never creates, removes, merges or relabels instances.

## Field of interest
Instances with no pixel inside the image eroded by 50 px are removed. Instances crossing that border keep their full mask.
