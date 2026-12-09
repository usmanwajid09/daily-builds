import numpy as np
import pytest
from kernel_perceptron.kernel_perceptron import KernelPerceptron


def make_blobs(seed=0, n=60, sep=3.0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal([0, 0], 1, (n, 2)),
                   rng.normal([sep, sep], 1, (n, 2))])
    y = np.array([0] * n + [1] * n)
    p = rng.permutation(len(y))
    return X[p], y[p]


def make_xor(seed=0, n=50):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0], [3, 3], [0, 3], [3, 0]], dtype=float)
    X = np.vstack([rng.normal(c, 0.6, (n, 2)) for c in centres])
    y = np.array([0] * (2 * n) + [1] * (2 * n))
    p = rng.permutation(len(y))
    return X[p], y[p]


def test_linear_kernel_separable():
    X, y = make_blobs(sep=6.0)
    m = KernelPerceptron(kernel="linear").fit(X, y)
    assert m.score(X, y) >= 0.95
    assert m.mistakes_history_[-1] == 0


def test_rbf_solves_xor():
    X, y = make_xor()
    m = KernelPerceptron(kernel="rbf").fit(X, y)
    assert m.score(X, y) >= 0.95


def test_linear_kernel_fails_xor():
    X, y = make_xor()
    m = KernelPerceptron(kernel="linear", max_iter=20).fit(X, y)
    assert m.score(X, y) < 0.85


def test_poly_kernel_circle():
    rng = np.random.default_rng(1)
    inner = rng.normal(0, 0.5, (60, 2))
    angles = rng.uniform(0, 2 * np.pi, 60)
    outer = np.column_stack([3 * np.cos(angles), 3 * np.sin(angles)]) \
        + rng.normal(0, 0.2, (60, 2))
    X = np.vstack([inner, outer]); y = np.array([0] * 60 + [1] * 60)
    m = KernelPerceptron(kernel="poly", degree=2).fit(X, y)
    assert m.score(X, y) >= 0.95


def test_support_points_are_subset():
    X, y = make_blobs()
    m = KernelPerceptron(kernel="rbf").fit(X, y)
    assert 0 < len(m.support_) < len(X)
    assert np.all(np.any(m.dual_coef_[:, m.support_] != 0, axis=0))


def test_decision_sign_matches_predict():
    X, y = make_blobs()
    m = KernelPerceptron(kernel="rbf").fit(X, y)
    assert np.array_equal(np.where(m.decision_function(X) >= 0, 1, 0),
                          m.predict(X))


def test_multiclass_ovr():
    rng = np.random.default_rng(2)
    centres = [[0, 0], [4, 0], [2, 4]]
    X = np.vstack([rng.normal(c, 0.8, (40, 2)) for c in centres])
    y = np.array([0] * 40 + [1] * 40 + [2] * 40)
    m = KernelPerceptron(kernel="rbf").fit(X, y)
    assert m.score(X, y) >= 0.95
    assert m.decision_function(X).shape == (120, 3)


def test_string_labels():
    X, y = make_blobs()
    y = np.where(y == 1, "yes", "no")
    m = KernelPerceptron(kernel="linear").fit(X, y)
    assert set(np.unique(m.predict(X))) <= {"yes", "no"}
    assert m.score(X, y) >= 0.95


def test_gamma_default_and_explicit():
    X, y = make_blobs()
    m = KernelPerceptron(kernel="rbf").fit(X, y)
    assert m.gamma_ == pytest.approx(0.5)
    m2 = KernelPerceptron(kernel="rbf", gamma=0.1).fit(X, y)
    assert m2.gamma_ == 0.1 and m2.score(X, y) >= 0.9


def test_predict_shape():
    X, y = make_blobs()
    pred = KernelPerceptron().fit(X, y).predict(X[:8])
    assert pred.shape == (8,)


def test_invalid_hyperparams():
    for kwargs in ({"kernel": "sigmoid"}, {"gamma": 0}, {"degree": 0},
                   {"eta0": 0}, {"max_iter": 0}):
        with pytest.raises(ValueError):
            KernelPerceptron(**kwargs)


def test_invalid_inputs():
    X, y = make_blobs()
    with pytest.raises(ValueError):
        KernelPerceptron().fit(X.ravel(), y)
    with pytest.raises(ValueError):
        KernelPerceptron().fit(X, y[:-1])
    with pytest.raises(ValueError):
        KernelPerceptron().fit(X, np.zeros(len(y), dtype=int))
    with pytest.raises(ValueError):
        KernelPerceptron().fit(np.full_like(X, np.nan), y)


def test_predict_before_fit_and_wrong_features():
    X, y = make_blobs()
    with pytest.raises(ValueError):
        KernelPerceptron().predict(X)
    m = KernelPerceptron(max_iter=5).fit(X, y)
    with pytest.raises(ValueError):
        m.predict(np.zeros((3, 5)))
