# Where the original cells went

| Original cells | Topic | New place |
|---|---|---|
| 0-1 | Random Forest scores | `detectors.forest_scores`, notebook 02 |
| 2-8, 177-178 | LSTM theory, RUL data, windows, split | `data`, `windows`, notebooks 01, 03 |
| 9-29, 68-76 | LSTM / GRU / TCN / Transformer | `rul.build_model`, notebook 04 |
| 15-19 | C-MAPSS score | `metrics.cmapss_score`, notebook 03 |
| 30-44 | Isolation Forest | `detectors.isolation_score`, `data.sensor_faults`, notebook 02 |
| 45-67, 181-182 | hybrid pipeline and comparison | `fusion`, notebook 06 |
| 77-81, 104-106 | SHAP interpretability | replaced by permutation importance (notebook 02); no `shap` dependency |
| 82 | streaming function | not ported (mixed incompatible quantities); see `detectors.SequentialDetector` |
| 83-93 | SVM | `data.gear_signals`, notebook 02; MFCC features (librosa) replaced by time and band features |
| 94-103 | XGBoost / LightGBM | notebook 02 uses scikit-learn gradient boosting |
| 107-127 | preprocessing and features | `preprocess`, notebook 01; `db4` wavelet replaced by Haar; PCA is used inside the detector |
| 128-167 | nonparametric detector, autoencoder, calibration | `detectors`, notebook 05; the LSTM autoencoder embedding variant is **not ported** |
| 168-176 | data generators | `data.advanced_degradation`, `data.regime_degradation` |
| 179-180 | generator comparison | not ported (the saved run failed with a `NameError`) |
| 183 | conclusions | see `docs/legacy_notes.md` |

Also not ported: model saving/loading and Kernel SHAP for the deep models. All original text is in `legacy_notes.md`; all original code is in `legacy/`.
