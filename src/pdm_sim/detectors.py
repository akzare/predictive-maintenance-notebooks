"""Forest anomaly scores and the nonparametric sequential detector.

The sequential detector follows Kurt, Yilmaz and Wang, "Real-time nonparametric anomaly
detection in high-dimensional settings" (arXiv:1809.05250), in the simplified form of the
original notebook: a scalar statistic, its empirical tail probability on nominal data, the
evidence ``log(alpha / p)``, and a CUSUM-like accumulator.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def isolation_score(model, X):
    """Anomaly score of a fitted ``IsolationForest``; **larger means more anomalous**.

    ``score_samples`` uses the opposite sign. The original notebook rescaled it so that 1 meant
    most *normal*, which produced a ROC-AUC of 0.000.
    """
    return -model.score_samples(X)


def forest_scores(model, X):
    """Three "uncertainty" scores of a fitted ``RandomForestClassifier``.

    ``disagreement`` (share of trees voting against the majority), ``low_confidence``
    (1 - max probability) and ``impurity`` (mean leaf impurity). All measure ambiguity between
    the *known* classes; none is large just because a sample is unlike the training data.
    """
    votes = np.stack([tree.predict(X).astype(int) for tree in model.estimators_])
    k = len(model.classes_)
    majority = np.max(np.stack([(votes == c).sum(axis=0) for c in range(k)]), axis=0)
    impurity = np.zeros(len(X))
    for tree in model.estimators_:
        value = tree.tree_.value[tree.apply(np.asarray(X, dtype=np.float32)), 0, :]
        impurity += 1 - value.max(axis=1) / value.sum(axis=1)
    return {"disagreement": 1 - majority / len(model.estimators_),
            "low_confidence": 1 - model.predict_proba(X).max(axis=1),
            "impurity": impurity / len(model.estimators_)}


class PCAResidual:
    """Squared distance from the principal subspace of nominal data."""

    def __init__(self, variance=0.95, n_components=None):
        self.variance, self.n_components = variance, n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        _, s, vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        r = self.n_components
        if r is None:
            r = int(np.searchsorted(np.cumsum(s ** 2) / np.sum(s ** 2), self.variance) + 1)
        self.components_ = vt[:min(r, len(s))]
        return self

    def __call__(self, X):
        Z = np.atleast_2d(np.asarray(X, dtype=float)) - self.mean_
        return np.sum((Z - (Z @ self.components_.T) @ self.components_) ** 2, axis=1)


class KNNDistance:
    """Sum of distances to the ``k`` nearest nominal reference points (the GEM statistic)."""

    def __init__(self, k=5):
        self.k = k

    def fit(self, X):
        self.tree_ = cKDTree(np.asarray(X, dtype=float))
        return self

    def __call__(self, X):
        d, _ = self.tree_.query(np.atleast_2d(np.asarray(X, dtype=float)), k=self.k)
        return d.reshape(-1, self.k).sum(axis=1)


def tail_probability(stat, nominal_sorted):
    """Empirical ``P(nominal > stat)`` with the add-one rule, so it is never zero."""
    n = len(nominal_sorted)
    above = n - np.searchsorted(nominal_sorted, stat, side="right")
    return (above + 1.0) / (n + 1.0)


def cusum(evidence, h=None):
    """``g_t = max(0, g_{t-1} + s_t)``. With ``h`` given, restart from zero after each alarm.

    Returns ``(g, alarm)``; without ``h`` the alarm array is all False.
    """
    g = np.empty(len(evidence))
    alarm = np.zeros(len(evidence), dtype=bool)
    acc = 0.0
    for t, s in enumerate(evidence):
        acc = max(0.0, acc + s)
        g[t] = acc
        if h is not None and acc >= h:
            alarm[t] = True
            acc = 0.0
    return g, alarm


class SequentialDetector:
    """Statistic -> empirical tail probability -> evidence -> CUSUM.

    ``fit`` needs two *separate* nominal sets: ``reference`` builds the statistic and
    ``calibration`` gives its null distribution. Both must be free of anomalies.
    """

    def __init__(self, statistic, alpha=0.05, h=10.0):
        if not 0 < alpha < 1 / np.e:
            raise ValueError("alpha must be between 0 and 1/e")
        self.statistic, self.alpha, self.h = statistic, alpha, h

    def fit(self, reference, calibration):
        self.statistic.fit(reference)
        self.nominal_ = np.sort(self.statistic(calibration))
        return self

    def evidence(self, X):
        return np.log(self.alpha / tail_probability(self.statistic(X), self.nominal_))

    def run(self, X, restart=True):
        return cusum(self.evidence(X), self.h if restart else None)


def run_length(evidence_fn, h, n_trials=100, max_len=5000, seed=0):
    """Monte Carlo time to first false alarm under nominal data.

    ``evidence_fn(rng, n)`` returns ``n`` evidence values from nominal data. Runs without an
    alarm are **censored** at ``max_len``: then ``arl_lower_bound`` is only a lower bound and
    must not be quoted as the average run length.
    """
    rng = np.random.default_rng(seed)
    lengths, censored = [], 0
    for _ in range(n_trials):
        g, _ = cusum(evidence_fn(rng, max_len))
        hit = np.flatnonzero(g >= h)
        if len(hit):
            lengths.append(hit[0] + 1)
        else:
            lengths.append(max_len)
            censored += 1
    return {"arl_lower_bound": float(np.mean(lengths)), "median": float(np.median(lengths)),
            "censored_fraction": censored / n_trials}
