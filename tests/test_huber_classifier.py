import numpy as np
import pytest
from huber_classifier.huber_classifier import HuberClassifier, modified_huber_loss


def make_data(seed=0, n=60, sep=3.0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal([0, 0], 1, (n, 2)), rng.normal([sep, sep], 1, (n, 2))])
    y = np.array([0] * n + [1] * n)
    p = rng.permutation(len(y))
    return X[p], y[p]


def test_loss_values():
    assert modified_huber_loss(2.0) == 0.0
    assert modified_huber_loss(1.0) == 0.0
    assert modified_huber_loss(0.0) == pytest.approx(1.0)
    assert modified_huber_loss(-1.0) == pytest.approx(4.0)
    assert modified_huber_loss(-2.0) == pytest.approx(8.0)


def test_loss_monotone_decreasing_in_margin():
    m = np.linspace(-3, 3, 50)
    assert np.all(np.diff(modified_huber_loss(m)) <= 1e-12)


def test_high_accuracy():
    X, y = make_data()
    assert HuberClassifier(n_epochs=300).fit(X, y).score(X, y) >= 0.95


def test_predict_labels_and_shape():
    X, y = make_data()
    pred = HuberClassifier(n_epochs=100).fit(X, y).predict(X)
    assert pred.shape == y.shape and set(np.unique(pred)) <= {0, 1}


def test_decision_function_sign_matches_predict():
    X, y = make_data()
    m = HuberClassifier(n_epochs=200).fit(X, y)
    assert np.array_equal(np.where(m.decision_function(X) >= 0, 1, 0), m.predict(X))


def test_loss_decreases():
    X, y = make_data()
    m = HuberClassifier(n_epochs=200).fit(X, y)
    assert m.loss_history_[-1] < m.loss_history_[0]


def test_multiclass_ovr():
    rng = np.random.default_rng(1)
    centres = [[0, 0], [4, 0], [2, 4]]
    X = np.vstack([rng.normal(c, 1, (40, 2)) for c in centres])
    y = np.array([0] * 40 + [1] * 40 + [2] * 40)
    m = HuberClassifier(n_epochs=300).fit(X, y)
    assert m.score(X, y) >= 0.90 and m.coef_.shape == (3, 2)
    assert m.decision_function(X).shape == (120, 3)


def test_string_labels():
    X, y = make_data()
    y = np.where(y == 1, "yes", "no")
    m = HuberClassifier(n_epochs=200).fit(X, y)
    assert set(np.unique(m.predict(X))) <= {"yes", "no"} and m.score(X, y) >= 0.9


def test_unscaled_features():
    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal([0, 0], [1, 1000], (60, 2)),
                   rng.normal([3, 3000], [1, 1000], (60, 2))])
    y = np.array([0] * 60 + [1] * 60)
    assert HuberClassifier(n_epochs=300).fit(X, y).score(X, y) >= 0.95


def test_robust_to_outliers():
    X, y = make_data(n=100)
    X[:5] = [20, 20]  # class-0 points deep in class-1 territory
    assert HuberClassifier(n_epochs=300).fit(X, y).score(X[10:], y[10:]) >= 0.9


def test_invalid_hyperparams():
    with pytest.raises(ValueError):
        HuberClassifier(learning_rate=0)
    with pytest.raises(ValueError):
        HuberClassifier(n_epochs=0)
    with pytest.raises(ValueError):
        HuberClassifier(alpha=-1)


def test_invalid_inputs():
    X, y = make_data()
    with pytest.raises(ValueError):
        HuberClassifier().fit(X.ravel(), y)
    with pytest.raises(ValueError):
        HuberClassifier().fit(X, y[:-1])
    with pytest.raises(ValueError):
        HuberClassifier().fit(X, np.zeros(len(y), dtype=int))
    with pytest.raises(ValueError):
        HuberClassifier().fit(np.full_like(X, np.nan), y)


def test_predict_before_fit_and_wrong_features():
    X, y = make_data()
    with pytest.raises(ValueError):
        HuberClassifier().predict(X)
    m = HuberClassifier(n_epochs=10).fit(X, y)
    with pytest.raises(ValueError):
        m.predict(np.zeros((3, 5)))
