"""Tests for rbf_network."""

import numpy as np
import pytest

from rbf_network.model import RBFNetwork, kmeans, make_blobs


def test_make_blobs():
    X, y = make_blobs(n=90, seed=0)
    assert X.shape == (90, 2)
    assert y.shape == (90,)
    assert set(np.unique(y)) == {0, 1, 2}
    assert np.all(np.bincount(y) == 30)
    with pytest.raises(ValueError):
        make_blobs(n=0)
    with pytest.raises(ValueError):
        make_blobs(n=10, std=0)


def test_kmeans_recovers_blobs():
    X, y = make_blobs(n=150, seed=1)
    centres, labels = kmeans(X, 3, seed=0)
    assert centres.shape == (3, 2)
    assert labels.shape == (150,)
    # each centre should sit near a true blob centre
    true = np.array([[0, 0], [4, 0], [2, 3.5]])
    for c in centres:
        assert np.min(np.linalg.norm(true - c, axis=1)) < 0.5
    with pytest.raises(ValueError):
        kmeans(X, 0)
    with pytest.raises(ValueError):
        kmeans(X, 200)


def test_fit_predict_and_accuracy():
    X_train, y_train = make_blobs(n=300, seed=0)
    X_test, y_test = make_blobs(n=150, seed=99)
    net = RBFNetwork(n_centres=12, ridge=1.0, seed=0)
    net.fit(X_train, y_train)
    assert net.centres_.shape == (12, 2)
    assert net.widths_.shape == (12,)
    assert np.all(net.widths_ > 0)
    assert net.coef_.shape == (13, 3)  # 12 units + bias, 3 classes
    preds = net.predict(X_test)
    assert preds.shape == (150,)
    assert set(np.unique(preds)) <= {0, 1, 2}
    assert net.accuracy(X_test, y_test) > 0.9
    assert net.accuracy(X_train, y_train) > 0.9


def test_more_centres_does_not_hurt_much():
    X_train, y_train = make_blobs(n=300, seed=0)
    X_test, y_test = make_blobs(n=150, seed=99)
    for n_centres in (6, 24):
        net = RBFNetwork(n_centres=n_centres, seed=0)
        net.fit(X_train, y_train)
        assert net.accuracy(X_test, y_test) > 0.85


def test_single_centre_still_works():
    X_train, y_train = make_blobs(n=120, seed=0)
    net = RBFNetwork(n_centres=1, seed=0)
    net.fit(X_train, y_train)
    assert net.predict(X_train).shape == (120,)


def test_validation_errors():
    net = RBFNetwork(n_centres=4)
    with pytest.raises(ValueError):
        net.predict(np.zeros((3, 2)))  # not fitted
    X, y = make_blobs(n=30, seed=0)
    with pytest.raises(ValueError):
        RBFNetwork(n_centres=0)
    with pytest.raises(ValueError):
        RBFNetwork(ridge=-1.0)
    with pytest.raises(ValueError):
        RBFNetwork(width_scale=0.0)
    with pytest.raises(ValueError):
        net.fit(X, np.zeros(30, dtype=int))  # single class
    with pytest.raises(ValueError):
        net.fit(X[:3], y[:3])  # fewer samples than centres
    net.fit(X, y)
    with pytest.raises(ValueError):
        net.predict(np.zeros((2, 3)))  # wrong feature count
    with pytest.raises(ValueError):
        net.fit(np.full((10, 2), np.nan), y[:10])
