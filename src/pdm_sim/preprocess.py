"""Imputation, scaling, denoising and features."""
from __future__ import annotations

import numpy as np
from scipy import signal, stats


def impute(x, causal=False):
    """Fill NaNs column by column.

    ``causal=False`` interpolates (uses future samples: offline analysis only);
    ``causal=True`` holds the last value, which is what a streaming system can do.
    A leading gap takes the first observed value (0 if a column is entirely missing).
    """
    out = np.array(x, dtype=float, copy=True)
    two_d = out.ndim == 2
    out = out if two_d else out[:, None]
    idx = np.arange(len(out))
    for j in range(out.shape[1]):
        col = out[:, j]
        good = ~np.isnan(col)
        if good.all():
            continue
        if not good.any():
            col[:] = 0.0
        elif causal:
            last = np.maximum.accumulate(np.where(good, idx, 0))
            col[:] = col[last]
            col[:idx[good][0]] = col[idx[good][0]]
        else:
            col[~good] = np.interp(idx[~good], idx[good], col[good])
    return out if two_d else out[:, 0]


class Standardizer:
    """Per-column zero mean / unit variance, with statistics from the training data only."""

    def fit(self, x):
        x = np.asarray(x, dtype=float)
        x = x.reshape(-1, x.shape[-1])
        self.mean_ = np.nanmean(x, axis=0)
        std = np.nanstd(x, axis=0)
        self.scale_ = np.where(std > 0, std, 1.0)
        return self

    def transform(self, x):
        return (np.asarray(x, dtype=float) - self.mean_) / self.scale_


def moving_average(x, width=5, causal=False):
    """Boxcar filter along time. The causal form uses only past samples (delay (width-1)/2)."""
    x = np.asarray(x, dtype=float)
    two_d = x.ndim == 2
    y = x if two_d else x[:, None]
    lead = width - 1 if causal else (width - 1) // 2
    padded = np.pad(y, ((lead, width - 1 - lead), (0, 0)), mode="edge")
    out = np.stack([np.convolve(padded[:, j], np.ones(width) / width, mode="valid")
                    for j in range(y.shape[1])], axis=1)
    return out if two_d else out[:, 0]


def savgol(x, window=11, order=3):
    """Savitzky-Golay smoothing along time (non-causal)."""
    return signal.savgol_filter(np.asarray(x, dtype=float), window, order, axis=0)


def haar_denoise(x, level=4, threshold_scale=1.0):
    """Haar wavelet shrinkage with the universal soft threshold (one channel, offline).

    The original used ``db4`` from PyWavelets; Haar keeps the package dependency-free and
    gives a blockier result.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    block = 2 ** level
    pad = (-n) % block
    a = np.pad(x, (0, pad), mode="symmetric")
    details = []
    for _ in range(level):
        details.append((a[0::2] - a[1::2]) / np.sqrt(2))
        a = (a[0::2] + a[1::2]) / np.sqrt(2)
    sigma = np.median(np.abs(details[0])) / 0.6745
    thr = threshold_scale * sigma * np.sqrt(2 * np.log(len(x)))
    for d in reversed(details):
        d = np.sign(d) * np.maximum(np.abs(d) - thr, 0.0)
        up = np.empty(2 * len(a))
        up[0::2] = (a + d) / np.sqrt(2)
        up[1::2] = (a - d) / np.sqrt(2)
        a = up
    return a[:n]


def time_features(x):
    """RMS, peak, crest factor, skewness and (Pearson) kurtosis of one record."""
    x = np.asarray(x, dtype=float)
    rms = np.sqrt(np.mean(x ** 2))
    peak = np.max(np.abs(x))
    return {"rms": float(rms), "peak": float(peak), "crest": float(peak / rms) if rms > 0 else 0.0,
            "skew": float(stats.skew(x)), "kurtosis": float(stats.kurtosis(x, fisher=False))}


def band_energies(x, fs, edges):
    """Fraction of the (mean-removed) signal energy in each band ``[edges[i], edges[i+1])`` Hz."""
    x = np.asarray(x, dtype=float)
    power = np.abs(np.fft.rfft(x - x.mean())) ** 2
    power[1:len(x) // 2 + len(x) % 2] *= 2  # one-sided: double everything but DC and Nyquist
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    total = power.sum()
    return np.array([power[(freqs >= lo) & (freqs < hi)].sum() / total if total > 0 else 0.0
                     for lo, hi in zip(edges[:-1], edges[1:])])
