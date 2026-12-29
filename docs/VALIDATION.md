# Validation

## How the package is checked

* **Golden file** (`tests/data/legacy_generators_golden.npz`): produced by executing the original notebook's generator cells; the ported generators reproduce it.
* **Independent references**: PCA residual against scikit-learn's PCA; k-NN statistic against `NearestNeighbors`; forest scores against per-tree loops; filters against explicit loops; feature formulas against closed forms; run length against a geometric process.
* **Behaviour tests**: causal functions never look ahead; a detector finds an injected shift and is blinded by contaminated calibration.
* **Notebooks** execute from a clean kernel in the test suite (the sequence-model notebook only where TensorFlow is installed).
* **Mutation check** (`scripts/mutation_check.py`): 28 planted bugs, all noticed by the unit tests.

## Defects found in the original notebook

| Cell | Finding | Evidence | Now |
|---|---|---|---|
| 182 | The "LSTM" scores in the hybrid comparison are random numbers drawn according to the true labels; no LSTM runs. The Random Forest there is trained on a distance-percentile label and scored on its training data. | source of cell 182 | notebook 06 uses measured scores on held-out samples |
| 36, 43 | Isolation Forest score inverted (1 = most normal) | printed ROC-AUC 0.000; notebook 02 reproduces 0.000 and 1.000 with the sign fixed | `detectors.isolation_score` |
| 8 | Overlapping windows split at random into train / validation / test | GRU: RMSE 8.65 (window split) against 12.19 (unseen machines), notebook 04 | `windows.split_units` |
| 29 | Model ranking from that leaky split; the text calls the TCN fastest although the reported times show the Transformer marginally faster | slide and cell output | notebook 04 |
| 1 | Random Forest scored on its own training data; disagreement and purity presented as anomaly detectors | on fault types absent from training it detects 0-1 % (notebook 02) | `detectors.forest_scores` documents the limit |
| 90 | SVM AUC 1.0 on two classes with no overlap | notebook 02: 0.821 once wear levels overlap | `data.gear_signals(spread=...)` |
| 103 | Units ranked with probabilities that include training rows | source | held-out evaluation |
| 133 | "ARL ~ 2000" for every threshold is the simulation length (all trials censored) | cell output | `detectors.run_length` reports the censored fraction |
| 145, 154 | Scaler, autoencoder and "nominal" sets built from data including the fault segment | source; notebook 05 shows such calibration can blind the detector | separate clean reference and calibration sets |
| 159 | Detector demo processed windows 0-1999; the fault starts at sample 3062, so it was never reached | cell output | notebook 05 runs through the fault |
| 62, 82 | Fusion of min-max scores computed over the evaluated data; streaming function mixes unscaled and incompatible quantities | source | `fusion.NominalQuantile` |
| 179, 80 | Saved `NameError` and `KeyboardInterrupt` | cell outputs | every tutorial runs |

The `Layered_Predictive_Maintenance.pdf` slide deck of the old repository presents numbers from cells 29 and 182, so the findings above apply to it too.

## Claims corrected while building this package

First drafts of the new notebooks said that a 1-nearest-neighbour model would expose the window leakage (it does not: 16.6 against 15.9) and that the Random Forest would rank unseen faults at chance (its ranking score varies with the seed; its detection rate at the 0.5 threshold is what is near zero). Both were replaced by what the runs show.

## Measured results worth knowing

* RUL on unseen machines: extra trees on 12 window statistics, RMSE 9.36; LSTM 10.73, TCN 11.83, GRU 12.19, Transformer 12.74 (one seed, 15 epochs; more training and tuning could change the order).
* Fault types absent from training, at about 1 % false alarms: 5-NN distance detects 100 %, Isolation Forest 22-46 %, Random Forest (threshold 0.5) 0 %.
