# Legacy notebook (kept unmodified)

`anomaly_detection.ipynb` is the original 184-cell exploratory notebook, preserved exactly so nothing is lost.

**Do not reuse or cite its results.** In particular:

* **Cell 182 (the final hybrid comparison) did not run a temporal model.** Its "LSTM" scores are `np.random.uniform` values chosen according to the true labels. The LSTM and hybrid metrics in that cell are not results.
* The Isolation Forest score is inverted (cell 36; cell 43 prints ROC-AUC 0.000).
* RUL errors are measured on randomly split, overlapping windows.
* The saved run contains a `NameError` (cell 179) and a `KeyboardInterrupt` (cell 80).

The full list, with evidence, is in [`../docs/VALIDATION.md`](../docs/VALIDATION.md). Where each cell went: [`../docs/MIGRATION_GUIDE.md`](../docs/MIGRATION_GUIDE.md).
The notebook is also the input of the golden file in `../tests/data/`, so keep it in place if you want to regenerate that.
