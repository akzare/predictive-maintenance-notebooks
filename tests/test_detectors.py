import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from pdm_sim import data
from pdm_sim import detectors as dt
from pdm_sim import fusion


def test_isolation_score_is_high_for_anomalies():
    X, y = data.sensor_faults()
    model = IsolationForest(n_estimators=50, random_state=0).fit(X)
    assert roc_auc_score(y, dt.isolation_score(model, X)) > 0.99


def test_forest_scores_against_direct_computation():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] + rng.normal(size=200) > 0).astype(int)
    model = RandomForestClassifier(n_estimators=15, max_depth=3, random_state=0).fit(X, y)
    s = dt.forest_scores(model, X[:5])
    for i in range(5):
        votes = [int(t.predict(X[i:i + 1])[0]) for t in model.estimators_]
        assert s["disagreement"][i] == pytest.approx(1 - max(votes.count(0), votes.count(1)) / 15)
        leaf_imp = [1 - t.predict_proba(X[i:i + 1])[0].max() for t in model.estimators_]
        assert s["impurity"][i] == pytest.approx(np.mean(leaf_imp))
        assert s["low_confidence"][i] == pytest.approx(1 - model.predict_proba(X[i:i + 1])[0].max())


def test_pca_residual_against_scikit_learn():
    X = np.random.default_rng(1).normal(size=(300, 6)) @ np.random.default_rng(2).normal(size=(6, 6))
    stat = dt.PCAResidual(n_components=2).fit(X)
    pca = PCA(n_components=2).fit(X)
    ref = np.sum((X - pca.inverse_transform(pca.transform(X))) ** 2, axis=1)
    np.testing.assert_allclose(stat(X), ref, rtol=1e-9)


def test_pca_residual_chooses_the_rank_by_explained_variance():
    rng = np.random.default_rng(3)
    basis = np.linalg.qr(rng.normal(size=(10, 3)))[0]
    X = rng.normal(size=(2000, 3)) @ basis.T + 0.01 * rng.normal(size=(2000, 10))
    assert len(dt.PCAResidual(0.95).fit(X).components_) == 3


@pytest.mark.parametrize("k", [1, 5])
def test_knn_statistic_against_scikit_learn(k):
    rng = np.random.default_rng(4)
    ref, query = rng.normal(size=(100, 4)), rng.normal(size=(20, 4))
    d, _ = NearestNeighbors(n_neighbors=k).fit(ref).kneighbors(query)
    np.testing.assert_allclose(dt.KNNDistance(k).fit(ref)(query), d.sum(axis=1))


def test_tail_probability_is_strict_and_never_zero():
    nominal = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(dt.tail_probability(np.array([0.0, 2.0, 9.0]), nominal), [1.0, 0.6, 0.2])


def test_cusum_with_and_without_restart():
    s = np.array([-1.0, 2.0, 2.0, 2.0, -10.0, 1.0])
    g, a = dt.cusum(s)
    np.testing.assert_allclose(g, [0, 2, 4, 6, 0, 1])
    assert not a.any()
    g, a = dt.cusum(s, h=4.0)
    np.testing.assert_allclose(g, [0, 2, 4, 2, 0, 1])
    np.testing.assert_array_equal(a, [0, 0, 1, 0, 0, 0])


def test_detector_rejects_an_invalid_alpha():
    with pytest.raises(ValueError):
        dt.SequentialDetector(dt.PCAResidual(), alpha=0.5)


def test_detector_finds_a_persistent_shift_and_contamination_blinds_it():
    rng = np.random.default_rng(5)
    nominal = rng.normal(size=(4000, 3))
    stream = rng.normal(size=(600, 3))
    stream[300:] += 4.0
    clean = dt.SequentialDetector(dt.KNNDistance(5), alpha=0.05, h=10).fit(nominal[:2000], nominal[2000:])
    _, alarm = clean.run(stream)
    assert alarm[:300].sum() == 0 and alarm[300:310].any()
    bad = nominal[2000:].copy()
    bad[:400] += 8.0  # anomalies inside the "nominal" calibration set
    dirty = dt.SequentialDetector(dt.KNNDistance(5), alpha=0.05, h=10).fit(nominal[:2000], bad)
    assert not dirty.run(stream)[1].any()


def test_evidence_matches_its_definition():
    det = dt.SequentialDetector(dt.KNNDistance(1), alpha=0.1).fit(np.zeros((1, 1)), np.arange(1.0, 10)[:, None])
    assert det.evidence([[4.5]])[0] == pytest.approx(np.log(0.1 / (6 / 10)))


def test_run_length_of_a_known_process_and_censoring():
    always = dt.run_length(lambda rng, n: np.ones(n), h=7, n_trials=3, max_len=100)
    assert always["arl_lower_bound"] == 7 and always["censored_fraction"] == 0
    never = dt.run_length(lambda rng, n: -np.ones(n), h=7, n_trials=3, max_len=100)
    assert never["arl_lower_bound"] == 100 and never["censored_fraction"] == 1
    geom = dt.run_length(lambda rng, n: np.where(rng.random(n) < 0.02, 10.0, -100.0), h=5,
                         n_trials=2000, max_len=2000)
    assert geom["arl_lower_bound"] == pytest.approx(50, rel=0.08)


def test_quantile_calibration_and_fusion():
    q = fusion.NominalQuantile().fit([3.0, 1.0, 2.0, 4.0])
    np.testing.assert_allclose(q(np.array([0.0, 2.0, 99.0])), [0.0, 0.5, 1.0])
    out = fusion.fuse({"a": [1.0, 0.0], "b": [0.0, 0.0]}, {"a": 3, "b": 1})
    np.testing.assert_allclose(out, [0.75, 0.0])
    with pytest.raises(ValueError):
        fusion.fuse({"a": [1.0]}, {"b": 1.0})
