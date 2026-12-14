# Model weights

The weights are not part of the git history. They are intended to be distributed as the release asset `CellROI-1.0-Weights.zip` of version v1.0.0. They are **not publicly available yet**.

| File | SHA-256 |
|---|---|
| u24_full.pt | `c9a6d860b5667888b370ed40ee6942ef15548ebbe99d7d09a834e2e5b5ce52e0` |
| gms25_full.pt | `0f2690f00f7dbef750aaf325491a2ea499307bf66bbd2b2678478157b875ac81` |
| b0_full.pt | `bb7ccee914d89d40f75f93ca4fcda3b01e5ae0a69f1f625ee1d9b693cfb618af` |

## Install
After publication: `python scripts/download_weights.py`

From a local copy of the archive: `python scripts/download_weights.py --from-zip CellROI-1.0-Weights.zip`

Manually: unpack the three `.pt` files into `weights/` and compare the checksums above.

The loader uses `torch.load(..., weights_only=True)`. Inference never downloads anything.

## Terms
The MIT license of this repository covers the source code and documentation, **not the model weights**. Redistribution rights for the weights have not been confirmed. They were trained on Cell Tracking Challenge data, whose [conditions of use](https://celltrackingchallenge.net/datasets/) require permission for public non-challenge scientific use and for commercial use of the datasets, and do not mention trained models.
