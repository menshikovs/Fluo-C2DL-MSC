# Parameter configuration (identical for sequences 01 and 02)

The values are stored in `SW/config/release.json` or in the source code. None of them was chosen using test data.

| Group | Parameter | Value |
|---|---|---|
| Normalisation | centre / scale | median / max(P99.5 - median, 256) |
| Tiling | tile / stride / window / batch | 320 / 160 / Hann (floor 0.1) / 8 |
| Foreground | threshold | 0.5 (strict) |
| Adaptive F2 | seed / low / level | 0.575 / 0.35 / 3 (mean >= 0.70, max >= 0.85) |
| Adaptive F2 | minimum seed / minimum foreground area / EDT support | 30 px / 100 px / 4 px |
| Watershed | minimum region area | 60 px |
| Region merging | neck / boundary probability / depth / solidity | 0.70 / 0.90 / 0.15 / 0.40 |
| Size floor | training floor / training typical area | 1265.08 px / 11239 px |
| Size floor | applied floor | floor x min(1, estimated typical area / 11239) |
| Size floor | estimate | area-weighted median area of components of Pu > 0.5 (area >= 150 px) over the input sequence |
| V12 | Pg threshold / strip median / mean threshold | 0.5 / 0.75 / 0.5 |
| Field of interest | margin | 50 px (official value E for Fluo-C2DL-MSC) |
| Tracker | weights IoU / distance / area / shape | 1.0 / 1.0 / 0.5 / 0.3 |
| Tracker | gate (diameters) / maximum cost / maximum gap / gate growth | 1.6 / 2.2 / 3 / 0.5 |
| Tracker | optical flow / division detection / offline pass | off / off / off |

## Release-specific rules

The development pipeline was evaluated with one model per training sequence, and two post-processing parameters were set per training sequence. The release model is trained on both sequences, so one rule had to be fixed for each, before the release models were trained:

* Adaptive F2 seed threshold: midpoint of the two training-side calibrations (0.65 and 0.50).
* Size floor: training constants computed on the pooled instance areas of both sequences; the typical area of the input sequence is estimated from the FULL-U24 probabilities (development used a separate auxiliary network for this estimate).
* Field-of-interest filtering was added to meet the CTC result format.
