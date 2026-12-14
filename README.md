# Cell ROI

**Complementary Foreground Segmentation and Regional Marker-Guided Cell Tracking**

Cell ROI is a lightweight deep learning pipeline for instance segmentation and tracking of fluorescent microscopy cells, developed and evaluated on the Fluo-C2DL-MSC dataset from the Cell Tracking Challenge.

Version 1.0 combines complementary foreground predictors, regional marker-guided instance reconstruction and deterministic tracking in a reproducible, dataset-specific pipeline.

## Overview
* Three small U-Nets of one architecture (13.1 million parameters in total).
* Instances from region markers, watershed and region merging; a second foreground model may only extend existing instances.
* Output in Cell Tracking Challenge format; no division detection.
* Tested on Windows with an 8 GB GPU; peak GPU memory below 1 GB at inference.

## Visual examples
The images below are **synthetic**: procedurally generated shapes processed by the released weights. The challenge data may not be redistributed. The examples demonstrate the software, not its accuracy; errors such as a split-off protrusion are left visible.

![Pipeline stages on synthetic data](assets/segmentation_showcase.png)

![Tracking on synthetic data](assets/tracking_showcase.png)

![Tracking animation on synthetic data](assets/tracking_demo.gif)

To draw the same figures from the real sequences on your own machine: `python scripts/visualize.py --input SEQUENCE --weights weights`.

## Method
![Inference flow](assets/architecture.svg)

See [docs/method.md](docs/method.md).

## Results
| Protocol | SEG | DET | TRA | OP_CSB | OP_CTB |
|---|---:|---:|---:|---:|---:|
| Development, cross-sequence (3 seeds x 2 folds, development models) | 0.6174 | 0.9266 | 0.9135 | 0.7720 | 0.7655 |
| Released weights, **in-sample** (mean of both training sequences) | 0.6999 | 0.9771 | 0.9708 | 0.8385 | 0.8354 |
| Official test | pending | pending | pending | pending | pending |

The in-sample row was obtained on the same sequences used to train the released models. It is neither independent validation nor an official result, and it is not comparable with the first row. Details: [docs/evaluation.md](docs/evaluation.md).

## Installation
Python 3.12 is required; other versions are not supported by the pinned dependencies.

```
git clone https://github.com/menshikovs/cell-roi.git
cd cell-roi
```

Windows:

```
py -3.12 -m venv .venv
.venv\Scripts\activate
```

Linux (not tested):

```
python3.12 -m venv .venv
source .venv/bin/activate
```

GPU (CUDA 12.8, tested on Windows):

```
pip install -r requirements.txt
pip install --no-deps -e .
```

CPU (slow; executed only on short inputs):

```
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

`scripts/prepare_software.bat` (or `.sh`) performs the GPU installation including the training, test and figure dependencies.

## Pretrained weights
The weights belong to the v1.0.0 release, which is not published yet. Installation and checksums: [docs/weights.md](docs/weights.md).

## Quick start
```
python scripts/download_weights.py --from-zip CellROI-1.0-Weights.zip
python -m cellroi.inference --input path/to/sequence --output path/to/results --weights weights
python -m cellroi.validate path/to/sequence path/to/results
```
The input folder holds 2D 16-bit frames `t000.tif, t001.tif, ...`. Without data at hand: `python examples/synthetic_demo.py --weights weights`.

## Training from scratch
```
pip install -e ".[train]"
python training/prepare_data.py
python training/train.py u24
python training/train.py gms25
python training/train.py b0
```
See [docs/training.md](docs/training.md).

## Cell Tracking Challenge compatibility
Parameter-free entry points and the output format for the regular Cell Tracking Benchmark: [docs/ctc_submission.md](docs/ctc_submission.md).

## Repository structure
| Path | Content |
|---|---|
| `src/cellroi/` | inference pipeline, data handling, configuration |
| `training/` | training code |
| `configs/` | training settings |
| `ctc/` | challenge entry points and software documentation |
| `scripts/` | installation, weights, bundle, figures |
| `examples/` | synthetic demonstration |
| `tests/` | unit and synthetic end-to-end tests |
| `docs/`, `assets/` | documentation and figures |

## Reproducibility
[docs/reproducibility.md](docs/reproducibility.md). Run the tests with `pip install -e ".[dev,train]"` followed by `pytest`.

## Limitations
Dataset-specific model from two training sequences; unknown official held-out quality; no division detection; not for diagnostic use. Full list: [docs/limitations.md](docs/limitations.md), [MODEL_CARD.md](MODEL_CARD.md).

## Citation
Citation metadata will be added with the release. For the data, cite the Cell Tracking Challenge as requested on its [datasets page](https://celltrackingchallenge.net/datasets/) (https://doi.org/10.1038/s41592-023-01879-y).

## License
No license has been selected yet; until then no permission to reuse the code is granted beyond what the law and the hosting terms provide. Third-party components: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Acknowledgements
The training data are provided by the Cell Tracking Challenge; the Fluo-C2DL-MSC data were contributed by Dr. F. Prósper (Cell Therapy Laboratory, CIMA, Pamplona).
