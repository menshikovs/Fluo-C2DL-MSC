# Limitations

* Dataset-specific: built and tuned for Fluo-C2DL-MSC only. No claim for other data.
* Two training sequences; limited biological diversity.
* The development estimates reuse the same two sequences over many iterations.
* Quality of the released weights on unseen data is unknown until the official evaluation.
* The full-data training schedule and the combined post-processing constants were not validated separately.
* The marker-network recipe did not reproduce its earlier quality when retrained per fold in a later study.
* No cell division detection; no linking of reappearing cells; no interpolation of missed objects.
* Thin protrusions are often lost or split off; touching cells can be merged or divided wrongly.
* The size floor removes small objects and depends on statistics of the whole sequence.
* Instance reconstruction runs on the CPU and dominates the run time.
* Not validated for clinical or diagnostic use.
