# Reproducibility

## Inference
* The released software gave identical masks and track records in repeated runs on the development machine.
* With development weights and per-sequence parameters it reproduced the archived outputs of the development pipeline exactly.
* The files under `src/cellroi/` that form the pipeline are byte-identical to the released software; `scripts/build_ctc_bundle.py` assembles the challenge folder from them.
* `python -m cellroi.inference` produces the same output as the challenge entry points.

Other GPUs, drivers or library versions may give small numerical differences.

## Training
Deterministic settings: cuDNN benchmark off, deterministic algorithms, TF32 off, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, fixed thread counts, seeded NumPy and PyTorch generators. On the development machine, short runs gave identical batches and weights across processes and across resume. A second full training run was not performed, and bitwise reproduction on other hardware is not promised.

The training code here was reorganised from the release code by changing import statements and paths only; its batches match those of the release training for the first 20 steps of each model.

## Linux
The same seed gives different initial network weights on Linux than on Windows, where the released models were trained. Training there runs with a warning and will not reproduce the released weights bit for bit.

## Environment
Tested: Windows 11 x64, Python 3.12, PyTorch 2.8.0 with CUDA 12.8, RTX 5070 Laptop GPU (8 GB). Pinned versions: [requirements.txt](../requirements.txt). On Linux only the automated tests (CPU) have been run; GPU inference and training there are untested. The CPU path was executed only on short inputs.
