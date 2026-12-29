# Models and their limits

* **All data is synthetic.** No conclusion about real equipment follows. The "C-MAPSS-style" generator is not NASA C-MAPSS; only the scoring function is the PHM-2008 one.
* `data`: smooth, monotone degradation that depends on relative age, so RUL is far easier than on real fleets. `regime_degradation` switches operating regime independently every cycle.
* `preprocess`: `interpolate` imputation, centred filters, Savitzky-Golay and Haar shrinkage need future samples. Haar replaces the original's `db4` wavelet.
* `detectors`: the empirical p-value assumes nominal statistics from the same distribution as live data; drift, new operating points or autocorrelation break it. `run_length` resamples independently and so ignores correlation. PCA residual misses changes inside the principal subspace.
* `rul`: small models, one seed, no hyperparameter search. No uncertainty estimate on RUL.
* `fusion`: equal or hand-chosen weights; not learned.
* Nothing here is tested on an embedded target: no latency, memory or fixed-point measurements.
* Not a safety or maintenance-decision system.
