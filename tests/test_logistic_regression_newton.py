import numpy as np
import pytest

from logistic_regression_newton.logistic import LogisticRegressionNewton


def _blobs(seed: int = 0):
    rng = np.random.default_rng(seed)
    n = 50
    class0 = rng.normal(loc=[-2.0, -2.0], scale=1.0, size=(n, 2))
    class1 = rng.normal(loc=[2.0, 2.0], scale=1.0, size=(n, 2))
    x = np.vstack([class0, class1])
    y = np.array([0] * n + [1] * n)
    return x, y


def test_accuracy_on_separable_blobs():
    x, y = _blobs()
    model = LogisticRegressionNewton().fit(x, y)
    assert model.score(x, y) >= 0.95


def test_converges_in_few_iterations():
    x, y = _blobs()
    model = LogisticRegressionNewton().fit(x, y)
    assert model.converged_
    assert model.n_iter_ < 25


def test_predict_proba_rows_sum_to_one_and_in_range():
    x, y = _blobs()
    model = LogisticRegressionNewton().fit(x, y)
    proba = model.predict_proba(x)
    assert proba.shape == (len(y), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.all(proba >= 0.0) and np.all(proba <= 1.0)


def test_predict_agrees_with_predict_proba_argmax():
    x, y = _blobs()
    model = LogisticRegressionNewton().fit(x, y)
    preds = model.predict(x)
    proba = model.predict_proba(x)
    assert np.array_equal(preds, model.classes_[proba.argmax(axis=1)])


def test_score_returns_float_in_zero_one():
    x, y = _blobs()
    model = LogisticRegressionNewton().fit(x, y)
    acc = model.score(x, y)
    assert isinstance(acc, float)
    assert 0.0 <= acc <= 1.0


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        LogisticRegressionNewton().predict(np.array([[0.0, 0.0]]))


def test_predict_proba_before_fit_raises():
    with pytest.raises(RuntimeError):
        LogisticRegressionNewton().predict_proba(np.array([[0.0, 0.0]]))


def test_rejects_non_positive_C():
    with pytest.raises(ValueError):
        LogisticRegressionNewton(C=0)
    with pytest.raises(ValueError):
        LogisticRegressionNewton(C=-1.0)


def test_rejects_single_class():
    x = np.array([[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError):
        LogisticRegressionNewton().fit(x, np.array([1, 1]))


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        LogisticRegressionNewton().fit(
            np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([0])
        )


def test_rejects_1d_X():
    with pytest.raises(ValueError):
        LogisticRegressionNewton().fit(np.array([0.0, 1.0]), np.array([0, 1]))


def test_stronger_regularisation_shrinks_weights():
    x, y = _blobs()
    weak = LogisticRegressionNewton(C=100.0).fit(x, y)
    strong = LogisticRegressionNewton(C=0.01).fit(x, y)
    assert np.linalg.norm(strong.coef_) < np.linalg.norm(weak.coef_)


def test_fit_intercept_false():
    x, y = _blobs()
    model = LogisticRegressionNewton(fit_intercept=False).fit(x, y)
    assert model.intercept_ == 0.0
    assert model.score(x, y) >= 0.95


def test_accepts_non_zero_one_labels():
    x, y = _blobs()
    y_str = np.where(y == 1, "yes", "no")
    model = LogisticRegressionNewton().fit(x, y_str)
    assert set(model.predict(x)) <= {"yes", "no"}
    assert model.score(x, y_str) >= 0.95
