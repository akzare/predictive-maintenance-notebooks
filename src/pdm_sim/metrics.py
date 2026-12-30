"""Regression and detection metrics."""
from __future__ import annotations

import numpy as np


def rmse(y, pred):
    return float(np.sqrt(np.mean((np.ravel(pred) - np.ravel(y)) ** 2)))


def mae(y, pred):
    return float(np.mean(np.abs(np.ravel(pred) - np.ravel(y))))


def cmapss_score(y, pred):
    """PHM-2008 asymmetric score: late predictions (pred > truth) cost more than early ones.

    It is a *sum*, so it grows with the number of samples: compare only on the same test set.
    """
    d = np.ravel(pred).astype(float) - np.ravel(y)
    return float(np.sum(np.where(d < 0, np.expm1(-d / 13.0), np.expm1(d / 10.0))))


def alarm_onsets(alarm):
    """Indices where a boolean alarm sequence switches from off to on."""
    a = np.asarray(alarm, dtype=bool)
    return np.flatnonzero(a & ~np.r_[False, a[:-1]])


def detection_delay(alarm, start):
    """Samples from ``start`` to the first alarm at or after it (``None`` if never)."""
    hits = np.flatnonzero(np.asarray(alarm, dtype=bool)[start:])
    return int(hits[0]) if len(hits) else None
