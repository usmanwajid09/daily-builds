import numpy as np
import pytest
from soft_voting_weights.soft_voting_weights import SoftVotingWeights


def make_blobs(seed=0, n=1200):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [3.5, 3.5], [0.0, 3.5]])
    y = rng.integers(0, 3, n)
    return centers[y] + rng.normal(0, 1.0, (n, 2)), y


def test_accuracy_equal_weights():
    X, y = make_blobs()
    m = SoftVotingWeights().fit(X[:800], y[:800])
    assert m.score(X[800:], y[800:]) > 0.9


def test_member_probas_valid():
    X, y = make_blobs()
    m = SoftVotingWeights().fit(X, y)
    members = m.member_probas(X[:30])
    assert len(members) == 3
    for proba in members:
        assert proba.shape == (30, 3)
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert np.all((proba >= 0) & (proba <= 1))


def test_proba_rows_sum_to_one():
    X, y = make_blobs()
    proba = SoftVotingWeights().fit(X, y).predict_proba(X[:30])
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_single_member_weight_matches_member():
    X, y = make_blobs()
    m = SoftVotingWeights(weights=[0, 0, 1]).fit(X, y)
    assert np.allclose(m.predict_proba(X[:20]), m.member_probas(X[:20])[2])


def test_weights_normalised():
    X, y = make_blobs()
    m = SoftVotingWeights(weights=[2, 1, 1]).fit(X, y)
    assert np.allclose(m.weights_, [0.5, 0.25, 0.25])


def test_weight_search_improves_or_matches_validation():
    X, y = make_blobs()
    equal = SoftVotingWeights().fit(X[:600], y[:600])
    searched = SoftVotingWeights().fit(
        X[:600], y[:600], X_val=X[600:900], y_val=y[600:900],
        search_weights=True)
    assert (searched.score(X[600:900], y[600:900])
            >= equal.score(X[600:900], y[600:900]) - 1e-12)
    assert np.isclose(searched.weights_.sum(), 1.0)
    assert searched.score(X[900:], y[900:]) > 0.9


def test_weight_search_records_candidates():
    X, y = make_blobs()
    m = SoftVotingWeights().fit(X[:600], y[:600])
    m.search_weights(X[600:900], y[600:900], step=0.25)
    assert len(m.validation_scores_) == 15  # triples of quarters
    best = max(s["accuracy"] for s in m.validation_scores_)
    assert m.score(X[600:900], y[600:900]) == pytest.approx(best)


def test_predict_matches_proba_argmax():
    X, y = make_blobs()
    m = SoftVotingWeights().fit(X, y)
    assert np.array_equal(
        m.predict(X[:100]),
        m.classes_[np.argmax(m.predict_proba(X[:100]), axis=1)])


def test_each_member_alone_is_reasonable():
    X, y = make_blobs()
    for i in range(3):
        w = [0, 0, 0]; w[i] = 1
        m = SoftVotingWeights(weights=w).fit(X[:800], y[:800])
        assert m.score(X[800:], y[800:]) > 0.85


def test_string_labels():
    X, y = make_blobs()
    labels = np.array(["a", "b", "c"])[y]
    m = SoftVotingWeights().fit(X, labels)
    assert set(m.predict(X[:10])) <= {"a", "b", "c"}
    assert m.score(X, labels) > 0.9


def test_invalid_weights():
    for w in ([1, 1], [1, -1, 1], [0, 0, 0], [1, np.nan, 1]):
        with pytest.raises(ValueError, match="weights"):
            SoftVotingWeights(weights=w)


def test_invalid_params():
    with pytest.raises(ValueError, match="knn_k"):
        SoftVotingWeights(knn_k=0)
    with pytest.raises(ValueError, match="temperature"):
        SoftVotingWeights(temperature=0)
    with pytest.raises(ValueError, match="var_smoothing"):
        SoftVotingWeights(var_smoothing=0)


def test_knn_k_too_large():
    X, y = make_blobs(n=30)
    with pytest.raises(ValueError, match="knn_k"):
        SoftVotingWeights(knn_k=31).fit(X, y)


def test_search_requires_validation_data():
    X, y = make_blobs()
    with pytest.raises(ValueError, match="X_val"):
        SoftVotingWeights().fit(X, y, search_weights=True)
    with pytest.raises(ValueError, match="search_weights"):
        SoftVotingWeights().fit(X, y, X_val=X[:10], y_val=y[:10])
    m = SoftVotingWeights().fit(X[:600], y[:600])
    with pytest.raises(ValueError, match="step"):
        m.search_weights(X[600:], y[600:], step=0.3)
    with pytest.raises(ValueError, match="not seen"):
        m.search_weights(X[600:610], np.full(10, 9))


def test_single_class_and_shape_validation():
    with pytest.raises(ValueError, match="two classes"):
        SoftVotingWeights().fit(np.ones((10, 2)), np.zeros(10, int))
    X, y = make_blobs()
    with pytest.raises(ValueError):
        SoftVotingWeights().fit(X, y[:-1])
    with pytest.raises(ValueError, match="finite"):
        SoftVotingWeights().fit(
            np.array([[np.nan, 1.0]] * 10), np.array([0, 1] * 5))


def test_predict_before_fit_and_wrong_features():
    with pytest.raises(ValueError, match="not fitted"):
        SoftVotingWeights().predict(np.ones((2, 2)))
    X, y = make_blobs()
    m = SoftVotingWeights().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        m.predict(np.ones((2, 5)))
