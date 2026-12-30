import numpy as np
import pytest

from pdm_sim import metrics, windows


def test_windows_take_the_target_at_the_last_sample():
    seq = [np.arange(10)[:, None], np.arange(100, 105)[:, None]]
    X, y, unit = windows.make_windows(seq, [s[:, 0] * 2 for s in seq], width=4, step=2)
    assert X.shape == (5, 4, 1)
    np.testing.assert_allclose(y, 2 * X[:, -1, 0])
    np.testing.assert_array_equal(unit, [0, 0, 0, 0, 1])


def test_unit_split_is_disjoint_complete_and_seeded():
    parts = windows.split_units(200, seed=5)
    assert [len(p) for p in parts] == [140, 30, 30]
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(200))
    assert all(np.array_equal(a, b) for a, b in zip(parts, windows.split_units(200, seed=5)))
    with pytest.raises(ValueError):
        windows.split_units(10, (0.5, 0.6))


def test_one_step_pairs_predict_the_next_sample():
    X, y = windows.one_step_pairs(np.arange(8)[:, None], 3)
    assert len(X) == 5
    np.testing.assert_array_equal(y[:, 0], X[:, -1, 0] + 1)


def test_regression_metrics():
    y, p = np.array([10.0, 20.0]), np.array([13.0, 16.0])
    assert metrics.rmse(y, p) == pytest.approx(np.sqrt(12.5))
    assert metrics.mae(y, p) == pytest.approx(3.5)


def test_cmapss_score_penalizes_late_predictions_more():
    late = metrics.cmapss_score([0.0], [10.0])
    early = metrics.cmapss_score([0.0], [-10.0])
    assert late == pytest.approx(np.e - 1)
    assert early == pytest.approx(np.exp(10 / 13) - 1)
    assert late > early and metrics.cmapss_score([3.0], [3.0]) == 0


def test_alarm_onsets_and_delay():
    a = np.array([0, 1, 1, 0, 0, 1], bool)
    np.testing.assert_array_equal(metrics.alarm_onsets(a), [1, 5])
    assert metrics.detection_delay(a, 3) == 2
    assert metrics.detection_delay(a, 0) == 1
    assert metrics.detection_delay(np.zeros(4, bool), 0) is None
