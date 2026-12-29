# Changelog

## 0.1.0

First tested release, refactored from the single original notebook.

**Package `pdm_sim`**: `data`, `preprocess`, `windows`, `metrics`, `detectors`, `fusion`, `rul`.

**Notebooks**: six executed tutorials.

**Fixed**: inverted Isolation Forest score; random-window leakage in RUL; label-derived "LSTM" scores in the hybrid comparison (removed, replaced by measured scores); censored run length reported as ARL; calibration data containing the fault. Details in `docs/VALIDATION.md`.

**Tooling**: unit tests, notebook execution, golden file, mutation check, GitHub Actions.
