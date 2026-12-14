# Cell Tracking Challenge compatibility

Target: the regular Cell Tracking Benchmark, dataset Fluo-C2DL-MSC.

## Output
`mask000.tif, ...` (uint16, native size, background 0, one label per track) and `res_track.txt` (`L B E P` per line), restricted to the field of interest (50 px).

## Software folder
The challenge expects command-line software with one parameter-free entry point per sequence. `ctc/` holds these files; the folder to submit is assembled with

```
python scripts/build_ctc_bundle.py --weights weights --out dist/SW
```

`Fluo-C2DL-MSC-01.bat/.sh` and `-02` read `../Fluo-C2DL-MSC/NN` and write `../Fluo-C2DL-MSC/NN_RES`, relative to the software folder. The `.bat` files were run on Windows; the `.sh` files were only syntax-checked.

A structural check of a result folder: `python -m cellroi.validate INPUT_SEQUENCE RESULT_DIR`. It is this project's own structural check, not an official validator.

## Status
Registration requested; submission pending. No ranking, acceptance or official metric is claimed.

## Data terms
The challenge data may not be cloned or redistributed; download it from the challenge site and follow its conditions of use and citation request.
