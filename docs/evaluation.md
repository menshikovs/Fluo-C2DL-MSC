# Evaluation

Two different protocols are reported. They must not be compared with each other. Machine-readable values: [results.json](results.json).

![Local evaluation](../assets/local_evaluation.svg)

## A. Development: cross-sequence (historical)
Models trained on one sequence and evaluated on the other, two folds times three seeds, mean of six runs. These are not the released weights. The two sequences were reused over many development iterations, so these numbers are optimistic as estimates for unseen data.

| Pipeline | SEG | DET | TRA | OP_CSB | OP_CTB |
|---|---:|---:|---:|---:|---:|
| U24 | 0.5850 | 0.9259 | 0.9120 | 0.7554 | 0.7485 |
| U24 + B0/F2 | 0.6042 | 0.9204 | 0.9072 | 0.7623 | 0.7557 |
| R1-V12 (released design) | 0.6174 | 0.9266 | 0.9135 | 0.7720 | 0.7655 |

A development variant outside this release (E2-R1-V12) reached SEG 0.6182. It is not the released configuration.

## B. Released weights: full-training in-sample
| Sequence | SEG | DET | TRA | OP_CSB | OP_CTB |
|---|---:|---:|---:|---:|---:|
| 01 | 0.6639 | 0.9696 | 0.9621 | 0.8167 | 0.8130 |
| 02 | 0.7360 | 0.9846 | 0.9795 | 0.8603 | 0.8578 |
| Mean | 0.6999 | 0.9771 | 0.9708 | 0.8385 | 0.8354 |

These are in-sample results obtained on the same sequences used to train the released models. They are not independent validation or official test results.

## C. Official test
Pending submission and independent evaluation by the Cell Tracking Challenge organizers.
