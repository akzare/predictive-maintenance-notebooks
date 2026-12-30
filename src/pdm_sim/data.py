"""Synthetic data generators, ported from the original notebook.

Every generator is seeded with its own ``numpy.random.RandomState``, which reproduces the
original draws exactly without touching NumPy's global random state. None of these is real
equipment data.
"""
from __future__ import annotations

import numpy as np


def simple_rul_units(n_units=200, min_cycles=80, max_cycles=250, noise_std=0.05, seed=42):
    """Three-channel run-to-failure units. Returns ``(sequences, rul)``.

    Every channel depends on the *relative* age ``t / T``, so the remaining life is easy to
    recover from a short window only if the model has seen that unit before.
    """
    rng = np.random.RandomState(seed)
    sequences, targets = [], []
    for _ in range(n_units):
        T = rng.randint(min_cycles, max_cycles)
        t = np.arange(T)
        f1 = 1.0 - 0.7 * (t / T) + noise_std * rng.randn(T)
        f2 = 1.0 - 0.9 * (t / T) ** 1.5 + noise_std * rng.randn(T)
        f3 = 0.5 + 0.5 * np.sin(2 * np.pi * t / 50) - 0.5 * (t / T) + noise_std * rng.randn(T)
        sequences.append(np.stack([f1, f2, f3], axis=-1))
        targets.append((T - 1) - t)
    return sequences, targets


def advanced_degradation(n_units=50, min_cycles=150, max_cycles=350, noise_std=0.05,
                         anomaly_prob=0.01, seed=42):
    """Pressure / vibration / temperature with load mode, environment and fault type.

    Returns ``(sequences, rul, meta)``.
    """
    rng = np.random.RandomState(seed)
    sequences, targets, metas = [], [], []
    for _ in range(n_units):
        T = rng.randint(min_cycles, max_cycles)
        t = np.linspace(0, 1, T)
        mode = rng.choice([0, 1])
        env = rng.choice([0, 1])
        fault = rng.choice(["bearing", "seal", "thermal"])
        pressure = 50 + 2 * t + noise_std * rng.randn(T)
        vibration = 5 + 0.5 * np.exp(3 * t) + noise_std * rng.randn(T)
        temperature = 70 + 3 * np.sin(2 * np.pi * t * 3) + noise_std * rng.randn(T)
        if mode == 1:
            pressure += 5
            vibration += 1.5
            temperature += 2
        if env == 1:
            temperature += 5
            pressure += 1
        if fault == "bearing":
            vibration += 0.8 * np.exp(4 * t)
        elif fault == "seal":
            pressure += 3 * t ** 1.5
        else:
            temperature += 6 * t ** 2
        hit = rng.rand(T) < anomaly_prob
        pressure[hit] += rng.normal(10, 3, hit.sum())
        vibration[hit] += rng.normal(4, 1.5, hit.sum())
        temperature[hit] += rng.normal(8, 2, hit.sum())
        sequences.append(np.vstack([pressure, vibration, temperature]).T)
        targets.append(np.arange(T - 1, -1, -1))
        metas.append({"mode": int(mode), "environment": int(env), "fault_type": str(fault), "length": int(T)})
    return sequences, targets, metas


def regime_degradation(n_units=50, min_cycles=150, max_cycles=350, noise_std=0.05,
                       anomaly_prob=0.01, dropout_prob=0.02, seed=42):
    """The original's "C-MAPSS-style" generator (it is *not* NASA C-MAPSS data).

    Healthy / degrading / faulty stages, three operating regimes (drawn independently at every
    cycle, which real machines do not do), correlated noise, spikes and missing values (NaN).
    Returns ``(sequences, rul, meta, fault_labels)``.
    """
    rng = np.random.RandomState(seed)
    sequences, targets, metas, labels = [], [], [], []
    for _ in range(n_units):
        T = rng.randint(min_cycles, max_cycles + 1)
        t = np.linspace(0, 1, T)
        regimes = rng.choice([0, 1, 2], size=T, p=[0.2, 0.5, 0.3])
        env = rng.choice([0, 1, 2])
        health = np.zeros(T, dtype=int)
        low = max(1, T // 6)
        degrade = rng.randint(low, max(low + 1, T // 2))
        f_low = max(degrade + 1, T // 2)
        f_high = max(f_low + 1, T - 1)
        fault = rng.randint(f_low, f_high)
        health[degrade:fault] = 1
        health[fault:] = 2
        pressure = 50 + 2 * t + regimes * 2.0
        vibration = 5 + 0.5 * np.exp(3 * t) + regimes * 0.8
        temperature = 70 + 3 * np.sin(2 * np.pi * t * 3) + regimes * 1.5
        if env == 0:
            temperature -= 3
        elif env == 2:
            temperature += 5
            pressure += 1
        pressure += 0.5 * t * (health == 0)
        vibration += 0.3 * t * (health == 0)
        pressure += 3 * t ** 1.5 * (health == 1)
        vibration += 2 * np.exp(2 * t) * (health == 1)
        temperature += 4 * t ** 1.2 * (health == 1)
        pressure += 8 * t ** 2 * (health == 2)
        vibration += 5 * np.exp(3 * t) * (health == 2)
        temperature += 10 * t ** 2 * (health == 2)
        cov = np.array([[1.0, 0.6, 0.4], [0.6, 1.0, 0.5], [0.4, 0.5, 1.0]]) * noise_std ** 2
        noise = rng.multivariate_normal([0, 0, 0], cov, size=T)
        X = np.stack([pressure, vibration, temperature], axis=1) + noise
        hit = rng.rand(T) < anomaly_prob
        if hit.any():
            X[hit, 0] += rng.normal(10, 3, hit.sum())
            X[hit, 1] += rng.normal(4, 1.5, hit.sum())
            X[hit, 2] += rng.normal(8, 2, hit.sum())
        X[rng.rand(T, 3) < dropout_prob] = np.nan
        sequences.append(X)
        targets.append(np.arange(T - 1, -1, -1))
        metas.append({"environment": int(env), "regimes": regimes, "health": health,
                      "degrade_point": int(degrade), "fault_point": int(fault), "length": int(T)})
        labels.append((health == 2).astype(int))
    return sequences, targets, metas, labels


def sensor_faults(n_normal=1000, n_anomaly=50, seed=42):
    """Independent samples of (pressure, vibration, temperature). Returns ``(X, labels)``."""
    rng = np.random.RandomState(seed)
    p = rng.normal(50, 3, n_normal)
    v = 5 + 0.1 * (p - 50) + rng.normal(0, 0.5, n_normal)
    temp = 70 + 0.2 * (p - 50) + rng.normal(0, 2, n_normal)
    anomalies = np.column_stack([rng.normal(80, 5, n_anomaly), rng.normal(12, 1.5, n_anomaly),
                                 rng.normal(95, 4, n_anomaly)])
    X = np.vstack([np.column_stack([p, v, temp]), anomalies])
    return X, np.r_[np.zeros(n_normal, int), np.ones(n_anomaly, int)]


def wearing_sensors(n=2000, n_anomaly=40, seed=42):
    """A time series with slow vibration wear and isolated faults. Returns ``(X, labels)``."""
    rng = np.random.RandomState(seed)
    p = rng.normal(50, 2, n)
    v = rng.normal(5, 0.3, n)
    temp = rng.normal(70, 1.5, n)
    v += 0.002 * np.arange(n)
    idx = rng.choice(n, n_anomaly, replace=False)
    p[idx] += rng.normal(20, 5, n_anomaly)
    v[idx] += rng.normal(5, 1, n_anomaly)
    temp[idx] += rng.normal(10, 3, n_anomaly)
    labels = np.zeros(n, int)
    labels[idx] = 1
    return np.column_stack([p, v, temp]), labels


def periodic_process(T=10000, p=5, n_spikes=50, segment=200, shift=3.0, missing=0.01, seed=0):
    """Seasonal multichannel series with spikes, one persistent shift and missing values.

    Returns ``(X, labels, spike_times)``; ``labels`` marks only the persistent segment.
    """
    rng = np.random.RandomState(seed)
    slopes = rng.uniform(-1e-4, 1e-4, size=p)
    time = np.arange(T).astype(float)
    f1, f2 = 2 * np.pi / 24.0, 2 * np.pi / 168.0
    amps = rng.uniform(0.5, 1.5, size=p)
    phase = rng.uniform(0, 2 * np.pi, size=p)
    X = (np.outer(time, slopes) + np.sin(f1 * time[:, None] + phase) * amps
         + 0.5 * np.sin(f2 * time[:, None] + phase * 0.7) * (amps * 0.8))
    noise_std = rng.uniform(0.05, 0.2, size=p)  # drawn before the noise, as in the original
    X = X + rng.randn(T, p) * noise_std
    spikes = []
    for _ in range(n_spikes):
        t0 = rng.randint(0, T)
        feat = rng.randint(0, p)
        X[t0, feat] += rng.uniform(5.0, 10.0)
        spikes.append(t0)
    start = rng.randint(int(0.3 * T), int(0.7 * T))
    labels = np.zeros(T, dtype=bool)
    labels[start:start + segment] = True
    U, _ = np.linalg.qr(rng.randn(p, 3))
    orth = rng.randn(p)
    orth -= U @ (U.T @ orth)
    X[labels] += shift * orth / (np.linalg.norm(orth) + 1e-12)
    flat = X.flatten()
    flat[rng.choice(T * p, size=int(missing * T * p), replace=False)] = np.nan
    return flat.reshape(T, p), labels, np.array(spikes)


def gear_signals(n_per_class=200, n_samples=2048, wear=(0.1, 1.0), noise=0.1, spread=0.0, seed=0):
    """Gear-mesh tone plus a third harmonic whose amplitude is the wear level.

    ``spread`` randomizes the wear level per record; with ``spread=0`` and the original levels
    the two classes are trivially separable.
    """
    rng = np.random.RandomState(seed)
    t = np.linspace(0, 1, n_samples)
    X, y = [], []
    for label, level in enumerate(wear):
        for _ in range(n_per_class):
            a = level + spread * rng.randn()
            X.append(np.sin(2 * np.pi * 50 * t) + a * np.sin(2 * np.pi * 150 * t) + noise * rng.randn(n_samples))
            y.append(label)
    return np.array(X), np.array(y)


def failure_table(n=2000, seed=42):
    """Tabular compressor records with a noisy linear failure rule. Returns ``(X, y, names)``."""
    rng = np.random.RandomState(seed)
    names = ["pressure_var", "vibration_rms", "temp_drift", "run_hours", "load_cycles", "ambient_temp"]
    X = np.column_stack([rng.normal(5, 1, n), rng.normal(3, 0.5, n), rng.normal(0.1, 0.05, n),
                         rng.uniform(1000, 8000, n), rng.uniform(200, 2000, n), rng.normal(25, 5, n)])
    risk = (0.3 * X[:, 0] + 0.4 * X[:, 1] + 0.2 * X[:, 2] + 0.1 * (X[:, 3] / 8000) + rng.normal(0, 0.2, n))
    return X, (risk > np.quantile(risk, 0.7)).astype(int), names
