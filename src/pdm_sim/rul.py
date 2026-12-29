"""Remaining-useful-life models: NumPy baselines and optional Keras sequence models."""
from __future__ import annotations

import numpy as np


class MeanPredictor:
    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


class RidgeOnWindow:
    """Ridge regression on each window's per-channel mean, slope, last value and spread."""

    def __init__(self, ridge=1e-3):
        self.ridge = ridge

    @staticmethod
    def features(X):
        X = np.asarray(X, dtype=float)
        t = np.arange(X.shape[1]) - (X.shape[1] - 1) / 2
        slope = np.tensordot(X, t, axes=([1], [0])) / np.sum(t ** 2)
        return np.hstack([X.mean(axis=1), slope, X[:, -1], X.std(axis=1)])

    def fit(self, X, y):
        F = self.features(X)
        self.mu_, self.sd_ = F.mean(axis=0), F.std(axis=0) + 1e-12
        Z = (F - self.mu_) / self.sd_
        self.y0_ = float(np.mean(y))
        self.w_ = np.linalg.solve(Z.T @ Z + self.ridge * np.eye(Z.shape[1]), Z.T @ (y - self.y0_))
        return self

    def predict(self, X):
        return (self.features(X) - self.mu_) / self.sd_ @ self.w_ + self.y0_


def build_model(kind, width, channels, seed=0):
    """A small Keras regressor: ``"lstm"``, ``"gru"``, ``"tcn"`` or ``"transformer"``.

    Needs TensorFlow (``pip install -e ".[deep]"``).
    """
    import tensorflow as tf
    from tensorflow.keras import layers

    tf.keras.utils.set_random_seed(seed)
    inp = layers.Input(shape=(width, channels))
    if kind in ("lstm", "gru"):
        cell = layers.LSTM if kind == "lstm" else layers.GRU
        x = cell(32, return_sequences=True)(inp)
        x = cell(32)(x)
    elif kind == "tcn":
        x = inp
        for i in range(4):
            res = x
            for _ in range(2):
                x = layers.Conv1D(32, 3, padding="causal", dilation_rate=2 ** i, activation="relu")(x)
            if res.shape[-1] != 32:
                res = layers.Conv1D(32, 1)(res)
            x = layers.LayerNormalization()(layers.Add()([x, res]))
        # the last time step summarizes the whole past; averaging would blur the current age
        x = layers.Lambda(lambda z: z[:, -1, :], output_shape=(32,))(x)
    elif kind == "transformer":
        positions = tf.cast(tf.range(width)[:, None], "float32") / width
        x = layers.Dense(32)(inp)
        pos = layers.Lambda(lambda z: tf.tile(positions[None], [tf.shape(z)[0], 1, 1]),
                            output_shape=(width, 1))(x)
        x = layers.Dense(32)(layers.Concatenate()([x, pos]))  # attention alone ignores order
        for _ in range(2):
            h = layers.LayerNormalization()(x)
            x = layers.Add()([x, layers.MultiHeadAttention(num_heads=4, key_dim=8)(h, h)])
            h = layers.LayerNormalization()(x)
            x = layers.Add()([x, layers.Dense(32)(layers.Dense(64, activation="relu")(h))])
        x = layers.GlobalAveragePooling1D()(x)
    else:
        raise ValueError(f"unknown model kind: {kind}")
    x = layers.Dense(32, activation="relu")(x)
    model = tf.keras.Model(inp, layers.Dense(1)(x), name=kind)
    model.compile(optimizer=tf.keras.optimizers.Adam(3e-3, clipnorm=1.0), loss="mse")
    return model


def fit_model(model, train, val, epochs=10, batch_size=256, y_scale=100.0):
    """Train with targets divided by ``y_scale``; returns a predictor in the original units."""
    import tensorflow as tf

    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    model.fit(train[0], train[1] / y_scale, validation_data=(val[0], val[1] / y_scale),
              epochs=epochs, batch_size=batch_size, verbose=0, callbacks=[stop])
    return lambda X: model.predict(X, verbose=0, batch_size=1024).ravel() * y_scale
