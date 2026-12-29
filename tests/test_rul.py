import numpy as np
import pytest

from pdm_sim import rul


def test_window_features_of_a_line():
    X = (2.0 + 0.5 * np.arange(10))[None, :, None]
    mean, slope, last, std = rul.RidgeOnWindow.features(X)[0]
    assert (mean, slope, last) == pytest.approx((4.25, 0.5, 6.5))
    assert std == pytest.approx(np.std(0.5 * np.arange(10)))


def test_ridge_recovers_a_linear_target_and_beats_the_mean():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 8, 2))
    y = 3 * X[:, -1, 0] - 2 * X[:, :, 1].mean(axis=1) + 10
    pred = rul.RidgeOnWindow().fit(X, y).predict(X)
    assert np.abs(pred - y).max() < 1e-3
    np.testing.assert_allclose(rul.MeanPredictor().fit(X, y).predict(X), y.mean())


@pytest.mark.parametrize("kind", ["lstm", "gru", "tcn", "transformer"])
def test_keras_models_build_and_train_one_step(kind):
    pytest.importorskip("tensorflow")
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(32, 12, 3)), rng.uniform(0, 100, 32)
    predict = rul.fit_model(rul.build_model(kind, 12, 3), (X, y), (X, y), epochs=1, batch_size=16)
    assert predict(X).shape == (32,) and np.isfinite(predict(X)).all()


def test_unknown_model_kind():
    pytest.importorskip("tensorflow")
    with pytest.raises(ValueError):
        rul.build_model("mlp", 10, 3)
