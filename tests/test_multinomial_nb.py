import numpy as np
import pytest
from multinomial_nb.multinomial_nb import MultinomialNB


def make_data(seed=0, n_per=150):
    rng = np.random.default_rng(seed)
    p_a = np.full(20, 0.01); p_a[:5] = 0.17; p_a /= p_a.sum()
    p_b = np.full(20, 0.01); p_b[10:15] = 0.17; p_b /= p_b.sum()
    X = np.vstack([rng.multinomial(40, p_a, size=n_per),
                   rng.multinomial(40, p_b, size=n_per)])
    y = np.array(["a"] * n_per + ["b"] * n_per)
    return X, y


def test_high_accuracy():
    X, y = make_data()
    assert MultinomialNB().fit(X, y).score(X, y) > 0.95


def test_predict_proba_rows_sum_to_one():
    X, y = make_data()
    proba = MultinomialNB().fit(X, y).predict_proba(X[:10])
    assert proba.shape == (10, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.all((proba >= 0) & (proba <= 1))


def test_log_proba_consistent():
    X, y = make_data()
    m = MultinomialNB().fit(X, y)
    assert np.allclose(np.exp(m.predict_log_proba(X[:10])),
                       m.predict_proba(X[:10]))
    assert np.all(m.predict_log_proba(X[:10]) <= 0)


def test_feature_log_prob_normalised():
    X, y = make_data()
    m = MultinomialNB().fit(X, y)
    assert m.feature_log_prob_.shape == (2, 20)
    assert np.allclose(np.exp(m.feature_log_prob_).sum(axis=1), 1.0)


def test_classes_and_counts():
    X, y = make_data()
    m = MultinomialNB().fit(X, y)
    assert m.classes_.tolist() == ["a", "b"]
    assert m.class_count_.tolist() == [150.0, 150.0]
    assert np.allclose(m.feature_count_.sum(axis=1), 150 * 40)


def test_unseen_feature_gets_smoothed_prob():
    X = np.array([[5, 0], [4, 0], [0, 5], [0, 4]], dtype=float)
    y = np.array([0, 0, 1, 1])
    m = MultinomialNB(alpha=1.0).fit(X, y)
    assert np.all(np.isfinite(m.feature_log_prob_))
    assert m.predict(np.array([[0, 3]]))[0] == 1


def test_smaller_alpha_sharpens():
    X, y = make_data()
    sharp = MultinomialNB(alpha=0.01).fit(X, y)
    smooth = MultinomialNB(alpha=10.0).fit(X, y)
    assert sharp.feature_log_prob_.max() > smooth.feature_log_prob_.max()


def test_uniform_prior():
    X, y = make_data()
    m = MultinomialNB(fit_prior=False).fit(X, y)
    assert np.allclose(m.class_log_prior_, -np.log(2))


def test_explicit_prior_shifts_predictions():
    X = np.array([[2, 2], [2, 2], [2, 2], [2, 2]], dtype=float)
    y = np.array([0, 0, 1, 1])
    m = MultinomialNB(class_prior=[0.9, 0.1]).fit(X, y)
    assert m.predict(np.array([[2, 2]]))[0] == 0
    assert m.class_log_prior_[0] == pytest.approx(np.log(0.9))


def test_numeric_labels():
    X, _ = make_data()
    y = np.array([0] * 150 + [1] * 150)
    m = MultinomialNB().fit(X, y)
    assert set(np.unique(m.predict(X))) <= {0, 1}


def test_rejects_negative_counts():
    with pytest.raises(ValueError, match="non-negative"):
        MultinomialNB().fit(np.array([[1.0, -1.0]]), np.array([0]))


def test_rejects_bad_shapes():
    with pytest.raises(ValueError):
        MultinomialNB().fit(np.ones((4, 3)), np.array([0, 1]))
    with pytest.raises(ValueError):
        MultinomialNB().fit(np.ones(4), np.array([0, 1, 0, 1]))


def test_bad_alpha_and_prior():
    with pytest.raises(ValueError):
        MultinomialNB(alpha=0.0)
    X, y = make_data()
    with pytest.raises(ValueError, match="sum to 1"):
        MultinomialNB(class_prior=[0.5, 0.6]).fit(X, y)
    with pytest.raises(ValueError):
        MultinomialNB(class_prior=[1.0]).fit(X, y)


def test_predict_before_fit_and_mismatch():
    with pytest.raises(ValueError, match="not fitted"):
        MultinomialNB().predict(np.ones((2, 3)))
    X, y = make_data()
    m = MultinomialNB().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        m.predict(np.ones((2, 5)))


def test_held_out_accuracy():
    X, y = make_data(seed=2, n_per=200)
    m = MultinomialNB().fit(X[::2], y[::2])
    assert m.score(X[1::2], y[1::2]) > 0.9
