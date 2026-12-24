"""Tests for pocket_perceptron (separable, noisy, pocket guarantee)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from pocket_perceptron.pocket_perceptron import PocketPerceptron

X_SEP = np.array([[2, 2], [3, 1], [2, 3], [4, 2],
                  [-2, -1], [-3, -2], [-1, -3], [-4, -2]], dtype=float)
Y_SEP = np.array([1, 1, 1, 1, 0, 0, 0, 0])


def overlapping(rng, n=200):
    pos = rng.normal(loc=[1.2, 0], scale=1.0, size=(n // 2, 2))
    neg = rng.normal(loc=[-1.2, 0], scale=1.0, size=(n // 2, 2))
    X = np.vstack([pos, neg])
    y = np.array([1] * (n // 2) + [0] * (n // 2))
    order = rng.permutation(n)
    return X[order], y[order]


def final_accuracy(model, X, y):
    pred = np.where(X @ model.final_coef_ + model.final_intercept_ >= 0,
                    model.classes_[1], model.classes_[0])
    return float(np.mean(pred == y))


def test_separable_data_converges_perfectly_and_early():
    model = PocketPerceptron(max_epochs=1000).fit(X_SEP, Y_SEP)
    assert model.score(X_SEP, Y_SEP) == 1.0
    assert model.pocket_score_ == 1.0
    assert model.n_iter_ < 100  # stops once an epoch has no mistakes
    np.testing.assert_array_equal(model.predict(X_SEP), Y_SEP)


def test_predict_new_points_and_decision_sign():
    model = PocketPerceptron().fit(X_SEP, Y_SEP)
    assert list(model.predict([[5, 5], [-5, -5]])) == [1, 0]
    scores = model.decision_function(X_SEP)
    assert np.all(scores[Y_SEP == 1] >= 0)
    assert np.all(scores[Y_SEP == 0] < 0)


def test_string_and_signed_labels_round_trip():
    y_str = np.where(Y_SEP == 1, "yes", "no")
    model = PocketPerceptron().fit(X_SEP, y_str)
    assert set(model.predict([[5, 5], [-5, -5]])) == {"yes", "no"}
    assert model.score(X_SEP, y_str) == 1.0
    y_signed = np.where(Y_SEP == 1, 1, -1)
    model = PocketPerceptron().fit(X_SEP, y_signed)
    assert list(model.predict([[5, 5], [-5, -5]])) == [1, -1]


def test_pocket_never_worse_than_final_weights():
    for seed in range(5):
        X, y = overlapping(np.random.default_rng(seed))
        model = PocketPerceptron(max_epochs=100).fit(X, y)
        assert model.pocket_score_ >= final_accuracy(model, X, y)
        assert model.score(X, y) == pytest.approx(model.pocket_score_)
        # And never worse than the all-majority starting point.
        assert model.pocket_score_ >= max(np.mean(y == 0), np.mean(y == 1))


def test_pocket_beats_plain_perceptron_on_overlap():
    X, y = overlapping(np.random.default_rng(7))
    model = PocketPerceptron(max_epochs=200).fit(X, y)
    assert model.pocket_score_ > 0.8  # blobs overlap, but mostly separable
    assert model.pocket_score_ >= final_accuracy(model, X, y)


def test_xor_pocket_finds_best_linear_split():
    # XOR is not linearly separable; 3/4 is the best any line can do.
    X = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=float)
    y = np.array([1, 0, 0, 1])
    model = PocketPerceptron(max_epochs=50).fit(X, y)
    assert model.pocket_score_ == pytest.approx(0.75)
    assert model.score(X, y) == pytest.approx(0.75)


def test_label_noise_pocket_keeps_clean_boundary():
    pos = np.array([[2.0, 0.1 * i] for i in range(10)])
    neg = np.array([[-2.0, 0.1 * i] for i in range(10)])
    X = np.vstack([pos, neg, [[-2.0, 0.0]]])  # one mislabelled point
    y = np.array([1] * 10 + [0] * 10 + [1])
    model = PocketPerceptron(max_epochs=100).fit(X, y)
    assert model.pocket_score_ >= 20 / 21 - 1e-9
    assert list(model.predict([[3, 0], [-3, 0]])) == [1, 0]


def test_history_is_monotonic_and_complete():
    X, y = overlapping(np.random.default_rng(11), n=120)
    model = PocketPerceptron(max_epochs=40).fit(X, y)
    assert len(model.history_) == model.n_iter_
    assert all(b >= a for a, b in zip(model.history_, model.history_[1:]))
    assert model.history_[-1] == pytest.approx(model.pocket_score_)


def test_shuffle_is_reproducible_with_seed():
    X, y = overlapping(np.random.default_rng(5), n=100)
    a = PocketPerceptron(max_epochs=30, shuffle=True,
                         random_state=42).fit(X, y)
    b = PocketPerceptron(max_epochs=30, shuffle=True,
                         random_state=42).fit(X, y)
    np.testing.assert_array_equal(a.coef_, b.coef_)
    assert a.intercept_ == b.intercept_
    assert a.pocket_score_ == b.pocket_score_


def test_learning_rate_and_single_feature():
    X = np.array([[3.0], [2.0], [-2.0], [-3.0]])
    y = np.array([1, 1, 0, 0])
    for lr in (0.01, 0.5, 1.0, 10.0):
        model = PocketPerceptron(learning_rate=lr).fit(X, y)
        assert model.score(X, y) == 1.0
        assert list(model.predict([[10.0], [-10.0]])) == [1, 0]


def test_refit_replaces_classes_and_weights():
    model = PocketPerceptron().fit(X_SEP, Y_SEP)
    model.fit(X_SEP, np.where(Y_SEP == 1, "up", "down"))
    assert list(model.classes_) == ["down", "up"]
    assert model.predict([[5, 5]])[0] == "up"
    assert model.n_features_in_ == 2


def test_fit_returns_self_and_attributes():
    model = PocketPerceptron()
    assert model.fit(X_SEP, Y_SEP) is model
    assert model.coef_.shape == (2,)
    assert isinstance(model.intercept_, float)
    assert 0.0 <= model.pocket_score_ <= 1.0


def test_invalid_hyperparameters_rejected():
    for kwargs in ({"learning_rate": 0}, {"learning_rate": -1},
                   {"learning_rate": "x"}, {"learning_rate": float("inf")},
                   {"max_epochs": 0}, {"max_epochs": -3},
                   {"max_epochs": 2.5}, {"max_epochs": True},
                   {"shuffle": "yes"}, {"random_state": -1},
                   {"random_state": 1.5}):
        with pytest.raises(ValueError):
            PocketPerceptron(**kwargs)


def test_invalid_training_data_rejected():
    model = PocketPerceptron()
    bad_cases = [
        (None, Y_SEP), ("X", Y_SEP), (X_SEP.ravel(), Y_SEP),
        (np.empty((0, 2)), np.array([])),
        (np.array([[1.0, np.nan]] * 4), np.array([0, 0, 1, 1])),
        (np.array([[1.0, np.inf]] * 4), np.array([0, 0, 1, 1])),
        (X_SEP, None), (X_SEP, Y_SEP[:-1]),
        (X_SEP, np.zeros((8, 1), dtype=int)),
        (X_SEP, np.ones(8, dtype=int)),            # one class
        (X_SEP, np.array([0, 1, 2, 0, 1, 2, 0, 1])),  # three classes
        (np.array([[1.0, 2.0]]), np.array([1])),   # single sample
    ]
    for X, y in bad_cases:
        with pytest.raises(ValueError):
            model.fit(X, y)


def test_predict_before_fit_and_shape_mismatch():
    model = PocketPerceptron()
    with pytest.raises(ValueError):
        model.predict(X_SEP)
    with pytest.raises(ValueError):
        model.score(X_SEP, Y_SEP)
    model.fit(X_SEP, Y_SEP)
    with pytest.raises(ValueError):
        model.predict(np.zeros((3, 3)))  # wrong feature count
    with pytest.raises(ValueError):
        model.predict(np.array([1.0, 2.0]))  # 1-D
    with pytest.raises(ValueError):
        model.score(X_SEP, Y_SEP[:-2])
