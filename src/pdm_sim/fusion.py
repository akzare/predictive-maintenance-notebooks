"""Putting scores on a common scale before adding them."""
from __future__ import annotations

import numpy as np


class NominalQuantile:
    """Map a score to its quantile among nominal validation scores (0..1).

    Min-max scaling over the test set, as in the original, depends on the very samples being
    scored and on their single largest value.
    """

    def fit(self, nominal_scores):
        self.sorted_ = np.sort(np.ravel(nominal_scores))
        return self

    def __call__(self, scores):
        return np.searchsorted(self.sorted_, scores, side="right") / len(self.sorted_)


def fuse(scores, weights):
    """Weighted mean of named score arrays; weights are normalized to sum to one."""
    if set(scores) != set(weights):
        raise ValueError("scores and weights must have the same names")
    total = sum(weights.values())
    return sum(weights[k] / total * np.asarray(scores[k], dtype=float) for k in scores)
