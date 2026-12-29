# Predictive Maintenance Notebooks

[![tests](https://github.com/akzare/predictive-maintenance-notebooks/actions/workflows/tests.yml/badge.svg)](https://github.com/akzare/predictive-maintenance-notebooks/actions/workflows/tests.yml)

**Tested predictive-maintenance methods, explained in six executed notebooks.** Anomaly detection, remaining-useful-life (RUL) prediction, a real-time nonparametric change detector and score fusion, with the evaluation mistakes that make such results look better than they are shown and fixed. All data is synthetic.

![Window leakage in RUL, the sequential detector with clean and contaminated calibration, and detection of an unseen fault type](docs/figures/overview.png)

*Top left: the same model looks better when windows are split at random than on unseen machines. Top right and bottom left: the sequential detector finds a persistent fault when calibrated on clean data, and is blind when the fault is inside its calibration set. Bottom right: a supervised classifier does not detect a fault type it never saw. Reproduce with `python examples/overview_figure.py`.*

## Start here

| # | Notebook | You learn |
|---|---|---|
| 1 | [Data and preprocessing](notebooks/01_data_and_preprocessing.ipynb) | synthetic run-to-failure data; offline versus online imputation and filtering; vibration features |
| 2 | [Anomaly detection](notebooks/02_anomaly_detection.ipynb) | Isolation Forest, Random Forest, SVM, boosting; why supervised scores miss unseen faults |
| 3 | [RUL: leakage and baselines](notebooks/03_rul_leakage_and_baselines.ipynb) | split by machine, not by window; the asymmetric score |
| 4 | [Sequence models](notebooks/04_sequence_models.ipynb) | LSTM, GRU, TCN, Transformer against a tree baseline (needs TensorFlow) |
| 5 | [Sequential detector](notebooks/05_sequential_detector.ipynb) | empirical tail probabilities, CUSUM, calibration and run length |
| 6 | [Hybrid scoring](notebooks/06_hybrid_fusion.ipynb) | calibrating scores before fusing them; when fusion does not help; drift |

## Results in one table

| Question | Measured on the synthetic data |
|---|---|
| Does a neural network beat a simple baseline for RUL? | No: extra trees on 12 window statistics RMSE 9.4; LSTM 10.7, TCN 11.8, GRU 12.2, Transformer 12.7 (cycles, unseen machines) |
| What does splitting windows at random do? | GRU RMSE 8.7 instead of 12.2 |
| Can a supervised classifier find a new fault type? | 0 % detected; a 5-NN distance on normal data detects 100 % (about 1 % false alarms) |
| Does fusing detectors help? | Not here: the single detectors are already near perfect on these large faults |

## Quick start

```bash
git clone https://github.com/akzare/predictive-maintenance-notebooks.git
cd predictive-maintenance-notebooks
python -m pip install -e ".[dev,notebooks]"   # add ,deep for TensorFlow (which needs NumPy below 2.6)
python -m pytest -q                           # unit tests and notebook execution
python scripts/mutation_check.py              # plants 28 bugs and checks the tests notice
python examples/overview_figure.py            # regenerate the figure above
```

```python
import numpy as np
from pdm_sim import detectors as dt

rng = np.random.default_rng(0)
nominal = rng.normal(size=(4000, 3))
stream = rng.normal(size=(600, 3))
stream[300:] += 4.0                                   # a persistent fault
det = dt.SequentialDetector(dt.KNNDistance(5)).fit(nominal[:2000], nominal[2000:])
g, alarm = det.run(stream)
print(np.argmax(alarm))                               # first alarm, just after sample 300
```

## Modules (`src/pdm_sim/`)

| Module | What it does |
|---|---|
| `data` | seeded synthetic generators: run-to-failure units, sensor faults, periodic process, gear signals, failure table |
| `preprocess` | imputation (offline / causal), standardizing, filters, Haar shrinkage, time and band features |
| `windows` | sliding windows, unit-level splits |
| `metrics` | RMSE, MAE, PHM-2008 score, alarm onsets and delay |
| `detectors` | forest scores, PCA residual, k-NN distance, sequential detector, run length |
| `fusion` | quantile calibration and weighted fusion |
| `rul` | NumPy baselines and optional Keras sequence models |

## The original notebook

It is preserved in [`legacy/`](legacy/), but **its results should not be quoted**: among other problems, the "LSTM" scores in its final comparison were generated from the true labels, its Isolation Forest score was inverted, and its RUL errors came from overlapping windows split at random. The list with evidence is in [`docs/VALIDATION.md`](docs/VALIDATION.md).

## Documentation

* [`docs/VALIDATION.md`](docs/VALIDATION.md): how results are checked, and the defects found
* [`docs/MODEL_AND_LIMITS.md`](docs/MODEL_AND_LIMITS.md): assumptions and what is not modeled
* [`docs/MIGRATION_GUIDE.md`](docs/MIGRATION_GUIDE.md): where each original cell went
* [`docs/legacy_notes.md`](docs/legacy_notes.md): the original explanatory text, verbatim
* [`docs/PROVENANCE.md`](docs/PROVENANCE.md): sources, licensing questions, how the refactor was produced

## Video

A [walkthrough video](https://youtu.be/jEtGY2IeDNY) accompanies the original notebook. It predates the corrections above.

## Contributing

Issues and pull requests are welcome. New functions should come with a test against an independent reference and a line in `scripts/mutation_check.py`.

## License

See [`LICENSE.md`](LICENSE.md).
