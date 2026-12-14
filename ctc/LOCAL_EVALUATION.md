# Local evaluation - Cell ROI 1.0 — Fluo-C2DL-MSC Edition

## 1. Development: two-fold cross-sequence (historical)
Mean of 6 runs (2 folds x 3 seeds), models trained on one sequence and evaluated on the other. These are not the released weights.

| Source | SEG | DET | TRA | OP_CSB | OP_CTB |
|---|---|---|---|---|---|
| Development pipeline | 0.6174 | 0.9266 | 0.9135 | 0.7720 | 0.7655 |

## 2. FULL-TRAIN IN-SAMPLE METRICS (released weights)
Released models evaluated on the sequences they were trained on, with the official CTC DET/SEG/TRA tools. **In-sample: not LOSO, not validation, not test.** Nothing was selected from these numbers.

| Source | SEG | DET | TRA | OP_CSB | OP_CTB |
|---|---|---|---|---|---|
| Sequence 01 | 0.6639 | 0.9696 | 0.9621 | 0.8167 | 0.8130 |
| Sequence 02 | 0.7360 | 0.9846 | 0.9795 | 0.8603 | 0.8578 |
| Mean | 0.6999 | 0.9771 | 0.9708 | 0.8385 | 0.8354 |

### Effect of the field-of-interest filter (in-sample, mean)
| Source | SEG | DET | TRA | OP_CSB | OP_CTB |
|---|---|---|---|---|---|
| With filter (release) | 0.6999 | 0.9771 | 0.9708 | 0.8385 | 0.8354 |
| Without filter | 0.7025 | 0.9687 | 0.9638 | 0.8356 | 0.8332 |

Objects removed by the filter: sequence 01: 62 of 516; sequence 02: 14 of 225.

## 3. Official test data
NOT AVAILABLE.
