"""Tests for the Categorical Naive Bayes classifier."""

import numpy as np
import pytest

from categorical_nb.model import CategoricalNB


def _toy_data(seed=0):
    rng = np.random.default_rng(seed)
    n = 100
    y = rng.integers(0, 2, size=n)
    colour = np.where(y == 1, rng.choice([0, 2], size=n),
                      rng.choice([1, 0], size=n, p=[0.8, 0.2]))
    size = np.where(y == 1, rng.choice([1, 0], size=n, p=[0.9, 0.1]),
                    rng.choice([0, 1], size=n, p=[0.9, 0.1]))
    x = np.column_stack([colour, size]).astype(int)
    return x, y


def test_fits_and_predicts_with_high_accuracy():
    x, y = _toy_data()
    model = CategoricalNB().fit(x, y)
    assert model.score(x, y) >= 0.85


def test_predict_proba_rows_sum_to_one():
    x, y = _toy_data()
    model = CategoricalNB().fit(x, y)
    proba = model.predict_proba(x)
    assert proba.shape == (len(y), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-10)
    assert np.all((proba >= 0) & (proba <= 1))


def test_predict_matches_argmax_proba():
    x, y = _toy_data()
    model = CategoricalNB().fit(x, y)
    proba = model.predict_proba(x)
    expected = model.classes_[np.argmax(proba, axis=1)]
    np.testing.assert_array_equal(model.predict(x), expected)


def test_multiclass():
    rng = np.random.default_rng(3)
    n = 60
    y = np.repeat([0, 1, 2], n)
    x = np.column_stack([
        np.where(y == 0, 0, np.where(y == 1, 1, 2)),
        rng.integers(0, 2, size=3 * n),
    ])
    model = CategoricalNB().fit(x, y)
    assert model.score(x, y) >= 0.95
    assert set(model.classes_) == {0, 1, 2}


def test_laplace_smoothing_avoids_zero_probability():
    # Feature value 2 never appears with class 0 in training.
    x = np.array([[0], [0], [1], [1], [2], [2]])
    y = np.array([0, 0, 0, 0, 1, 1])
    model = CategoricalNB(alpha=1.0).fit(x, y)
    proba = model.predict_proba(np.array([[2]]))
    assert np.all(proba > 0)


def test_unseen_category_at_predict_time():
    x, y = _toy_data()
    model = CategoricalNB().fit(x, y)
    # Category 5 was never seen; should not crash or produce NaN.
    proba = model.predict_proba(np.array([[5, 5]]))
    assert np.all(np.isfinite(proba))
    assert abs(proba.sum() - 1.0) < 1e-10


def test_explicit_n_categories():
    x, y = _toy_data()
    model = CategoricalNB(n_categories=[3, 2]).fit(x, y)
    assert list(model.n_categories_) == [3, 2]
    assert model.score(x, y) >= 0.8


def test_rejects_negative_categories():
    x = np.array([[-1, 0], [0, 1]])
    y = np.array([0, 1])
    with pytest.raises(ValueError, match="non-negative"):
        CategoricalNB().fit(x, y)


def test_rejects_non_integer_values():
    x = np.array([[0.5, 0.0], [1.0, 1.0]])
    y = np.array([0, 1])
    with pytest.raises(ValueError, match="integer"):
        CategoricalNB().fit(x, y)


def test_rejects_mismatched_lengths():
    x = np.array([[0, 1], [1, 0]])
    y = np.array([0])
    with pytest.raises(ValueError, match="samples"):
        CategoricalNB().fit(x, y)


def test_rejects_negative_alpha():
    with pytest.raises(ValueError, match="alpha"):
        CategoricalNB(alpha=-0.5)


def test_rejects_1d_input():
    with pytest.raises(ValueError, match="2D"):
        CategoricalNB().fit(np.array([0, 1, 0]), np.array([0, 1, 0]))


def test_uniform_prior_option():
    x, y = _toy_data()
    model = CategoricalNB(fit_prior=False).fit(x, y)
    np.testing.assert_allclose(
        model.class_log_prior_, np.log([0.5, 0.5]), atol=1e-10
    )


def test_predict_before_fit_raises():
    with pytest.raises(AttributeError):
        CategoricalNB().predict(np.array([[0, 1]]))
