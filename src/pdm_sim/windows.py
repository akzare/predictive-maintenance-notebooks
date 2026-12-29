"""Sliding windows and leakage-free splits."""
from __future__ import annotations

import numpy as np


def make_windows(sequences, targets, width=30, step=1):
    """Windows ``(n, width, channels)``, the target at each window's last sample, and the unit id."""
    X, y, unit = [], [], []
    for i, (seq, tgt) in enumerate(zip(sequences, targets)):
        for s in range(0, len(seq) - width + 1, step):
            X.append(seq[s:s + width])
            y.append(tgt[s + width - 1])
            unit.append(i)
    return np.array(X, dtype=float), np.array(y, dtype=float), np.array(unit)


def split_units(n_units, fractions=(0.7, 0.15, 0.15), seed=0):
    """Disjoint unit indices for train / validation / test.

    Split machines, never windows: neighbouring windows share all but one sample, so a random
    window split puts near-copies of the test data into training.
    """
    if abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must sum to 1")
    order = np.random.default_rng(seed).permutation(n_units)
    cuts = np.cumsum([int(round(f * n_units)) for f in fractions[:-1]])
    return [np.sort(part) for part in np.split(order, cuts)]


def one_step_pairs(x, width):
    """``(windows, next_sample)`` for one-step-ahead prediction of a ``(T, channels)`` series."""
    x = np.asarray(x, dtype=float)
    X = np.stack([x[i:i + width] for i in range(len(x) - width)])
    return X, x[width:]
