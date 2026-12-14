# Training

## Data preparation
1. Download the training set (see [data/README.md](../data/README.md)) to `data/raw_train/Fluo-C2DL-MSC/`.
2. Install with `pip install -e ".[train]"` (editable, so that the data path resolves inside the repository).
3. Check the layout and write the combined manifest: `python training/prepare_data.py`. The released models used 96 frames (48 per sequence).

## Train
Training requires a CUDA GPU.
```
python training/train.py u24
python training/train.py gms25
python training/train.py b0
```
Outputs go to `runs/<model>/` (final weights, last checkpoint, log). An interrupted run resumes from `last.pt`.

## Recipe
| Setting | Value |
|---|---|
| Steps / batch / patch | 6000 / 8 / 320 x 320 |
| Optimiser | AdamW, peak learning rate 2e-3, weight decay 1e-4 |
| Schedule | one cycle over 6000 steps, 10 % warm-up |
| Loss | weighted binary cross-entropy + Dice, ignored pixels excluded |
| Gradient clipping / precision | 5.0 / FP16 with gradient scaling |
| Seed / initialisation | 0 / identical for the three networks |
| Weights kept | after the last step; no intermediate selection |

## Annotation semantics
* U24 and GMS25: gold segmentation pixels are positive (weight 1); silver components that contain a gold tracking marker are positive (weight 0.5); uncertain areas are ignored. A missing segmentation is not treated as background.
* B0: binary target `TRA > 0` with weight 1; pixels from outside the source image are ignored.

## Sampling and augmentation
Each batch slot draws sequence 01 or 02 with probability 0.5, then an augmented frame variant (flip, scale 0.9-1.1, rotation, brightness, contrast, gamma, noise, defocus, blur). The crop is centred on a positive pixel with probability 0.7, otherwise placed uniformly.

GMS25 then replaces 2 of the 8 patches (25 %) by guided patches: sequence with probability 0.5, then an annotated frame and a gold object, with up to 8 attempts to keep the object in the crop.

## After training
Copy `runs/u24/final_weights.pt` to `weights/u24_full.pt` (likewise `gms25_full.pt`, `b0_full.pt`), then run inference, or build the challenge software folder with `python scripts/build_ctc_bundle.py --weights weights --out dist/SW`. The post-processing constants were fixed for the released models and were not recalibrated.

## Released training run
18000 attempted steps in total, 17995 successful optimiser steps (5 skipped by mixed-precision scaling), 144000 patches; about 20 minutes per model on an RTX 5070 Laptop GPU with about 2.2 GB of GPU memory. Machine-readable settings: [`configs/training.json`](../configs/training.json).
