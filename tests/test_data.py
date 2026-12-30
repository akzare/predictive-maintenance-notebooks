from pathlib import Path

import numpy as np
import pytest

from pdm_sim import data

GOLD = np.load(Path(__file__).parent / "data" / "legacy_generators_golden.npz")


def same(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


def test_simple_units_match_the_original():
    seq, rul = data.simple_rul_units()
    same(seq[3], GOLD["simple_x"])
    assert [len(s) for s in seq] == list(GOLD["simple_len"])
    assert rul[0][-1] == 0 and rul[0][0] == len(seq[0]) - 1


def test_advanced_and_regime_generators_match_the_original():
    seq, _, meta = data.advanced_degradation(n_units=5, anomaly_prob=0.02)
    same(np.vstack(seq), GOLD["adv_x"])
    assert len(meta) == 5
    seq, rul, _, faults = data.regime_degradation(n_units=5, min_cycles=150, max_cycles=250, seed=123)
    same(np.vstack(seq), GOLD["reg_x"])  # NaNs must be in the same places too
    same(np.concatenate(faults), GOLD["reg_f"])
    assert all(r[-1] == 0 for r in rul)


def test_point_and_tabular_generators_match_the_original():
    same(data.sensor_faults()[0], GOLD["faults_x"])
    X, labels = data.wearing_sensors()
    same(X, GOLD["wear_x"])
    assert labels.sum() == 40
    X, y, names = data.failure_table()
    same(X, GOLD["tab_x"])
    same(y, GOLD["tab_y"])
    assert len(names) == X.shape[1]


def test_periodic_process_matches_and_labels_only_the_segment():
    X, labels, spikes = data.periodic_process()
    same(X[::7], GOLD["per_x"])
    np.testing.assert_array_equal(labels, GOLD["per_l"])
    assert labels.sum() == 200 and len(spikes) == 50


def test_generators_leave_the_global_random_state_alone():
    np.random.seed(1)
    expected = np.random.rand()
    np.random.seed(1)
    data.sensor_faults()
    assert np.random.rand() == expected


@pytest.mark.parametrize("spread", [0.0, 0.3])
def test_gear_signals_have_the_requested_harmonic(spread):
    X, y = data.gear_signals(n_per_class=50, noise=0.0, spread=spread)
    amp = 2 * np.abs(np.fft.rfft(X, axis=1)[:, 150]) / X.shape[1]
    assert amp[y == 0].mean() == pytest.approx(0.1, abs=0.1 + spread / 2)
    assert amp[y == 1].mean() == pytest.approx(1.0, abs=0.15)
