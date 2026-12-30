import numpy as np
import pytest
from scipy import stats

from pdm_sim import preprocess as pp


def test_impute_interpolates_offline_and_holds_online():
    x = np.array([np.nan, 1.0, np.nan, np.nan, 4.0, np.nan])
    np.testing.assert_allclose(pp.impute(x), [1, 1, 2, 3, 4, 4])
    np.testing.assert_allclose(pp.impute(x, causal=True), [1, 1, 1, 1, 4, 4])
    assert np.isnan(x[0]), "input must not be modified"


def test_causal_impute_never_uses_the_future():
    x = np.random.default_rng(0).normal(size=(200, 3))
    x[::7] = np.nan
    np.testing.assert_allclose(pp.impute(x, causal=True)[:100], pp.impute(x[:100], causal=True))


def test_standardizer_uses_only_training_statistics():
    train = np.array([[0.0, 5.0], [2.0, 5.0]])
    s = pp.Standardizer().fit(train)
    np.testing.assert_allclose(s.transform([[3.0, 7.0]]), [[2.0, 2.0]])


@pytest.mark.parametrize("causal", [False, True])
def test_moving_average_against_a_loop(causal):
    x = np.random.default_rng(1).normal(size=40)
    y = pp.moving_average(x, 5, causal)
    lead = 4 if causal else 2
    assert len(y) == len(x)
    for i in range(4, 36):
        assert y[i] == pytest.approx(x[i - lead:i - lead + 5].mean())


def test_causal_moving_average_never_uses_the_future():
    x = np.random.default_rng(2).normal(size=50)
    np.testing.assert_allclose(pp.moving_average(x, 7, True)[:30], pp.moving_average(x[:30], 7, True))


def test_savgol_keeps_a_cubic():
    t = np.linspace(-1, 1, 50)
    np.testing.assert_allclose(pp.savgol(t ** 3, 11, 3), t ** 3, atol=1e-10)


def test_haar_reconstructs_without_threshold_and_reduces_noise_with_it():
    rng = np.random.default_rng(3)
    clean = np.repeat([0.0, 2.0, -1.0, 1.0], 256)
    noisy = clean + 0.3 * rng.normal(size=clean.size)
    np.testing.assert_allclose(pp.haar_denoise(noisy[:1001], threshold_scale=0.0), noisy[:1001], atol=1e-12)
    err = np.mean((pp.haar_denoise(noisy, level=5) - clean) ** 2)
    assert err < 0.2 * np.mean((noisy - clean) ** 2)


def test_time_features_of_a_sine_and_of_gaussian_noise():
    t = np.arange(10000) / 10000
    f = pp.time_features(3 * np.sin(2 * np.pi * 10 * t))
    assert f["rms"] == pytest.approx(3 / np.sqrt(2), rel=1e-6)
    assert f["crest"] == pytest.approx(np.sqrt(2), rel=1e-4)
    assert f["kurtosis"] == pytest.approx(1.5, rel=1e-4)
    g = np.random.default_rng(4).normal(size=200000)
    assert pp.time_features(g)["kurtosis"] == pytest.approx(3.0, abs=0.05)
    assert pp.time_features(g)["skew"] == pytest.approx(stats.skew(g))


def test_band_energies_sum_to_one_and_find_the_tone():
    fs = 1000
    t = np.arange(1000) / fs
    x = 5 + np.sin(2 * np.pi * 50 * t) + 2 * np.sin(2 * np.pi * 150 * t)
    np.testing.assert_allclose(pp.band_energies(x, fs, [0, 100, 200, 501]), [0.2, 0.8, 0.0], atol=1e-12)


def test_haar_universal_threshold_removes_pure_noise_details():
    x = np.random.default_rng(5).normal(size=1024)
    block_means = np.repeat(x.reshape(-1, 8).mean(axis=1), 8)
    assert np.mean(np.abs(pp.haar_denoise(x, level=3) - block_means) > 1e-9) < 0.02


def test_band_energies_weigh_a_nyquist_tone_correctly():
    fs = 1000
    n = np.arange(1000)
    x = np.sin(2 * np.pi * 50 * n / fs) + (-1.0) ** n  # mean square 0.5 and 1.0
    np.testing.assert_allclose(pp.band_energies(x, fs, [0, 100, 501]), [1 / 3, 2 / 3], atol=1e-12)
