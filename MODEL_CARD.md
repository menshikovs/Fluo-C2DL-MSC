# Model card: Cell ROI 1.0, Fluo-C2DL-MSC Edition

## Model details
Three 2D U-Nets (4,367,641 parameters each): primary foreground (U24), complementary foreground (GMS25), regional markers (B0), combined by fixed reconstruction and tracking rules. Version 1.0.0. Author: Akims Meņšikovs (independent).

Licensing: the source code is MIT-licensed; the model weights are not covered by that license and their redistribution has not been confirmed (see [docs/weights.md](docs/weights.md)).

## Intended use
Research on instance segmentation and tracking of cells in data like Fluo-C2DL-MSC, and reproduction of this pipeline.

## Out-of-scope use
Clinical or diagnostic use; other microscopy modalities or cell types without new validation; analyses that depend on division or lineage detection.

## Training data
Official Fluo-C2DL-MSC training set: two sequences, 96 frames, gold and silver segmentation truth and gold tracking truth. No external data, no pretrained weights, no pseudo-labels.

## Architecture and training
See [docs/architecture.md](docs/architecture.md) and [docs/training.md](docs/training.md).

## Evaluation
Development cross-sequence means: SEG 0.617, DET 0.927, TRA 0.914 (other weights, same design). Released weights, in-sample only: SEG 0.700, DET 0.977, TRA 0.971. Official test: registration requested; submission pending. See [docs/evaluation.md](docs/evaluation.md).

## Computational requirements
Inference on 48 frames of about 1 megapixel took roughly 1 to 3 minutes on an RTX 5070 Laptop GPU, with about 2.7 GB of RAM and 0.8 GB of reserved GPU memory. Training takes about 20 minutes per network and 2.2 GB of GPU memory.

## Limitations
Dataset-specific; two independent training sequences with limited biological diversity; historical reuse of validation data; unknown official held-out quality; no cell division detection; no established clinical validation; not intended for diagnostic medical use.

## Reproducibility
Deterministic inference on the tested machine; deterministic training settings. See [docs/reproducibility.md](docs/reproducibility.md).
