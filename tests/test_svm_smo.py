import numpy as np
import pytest

from svm_smo.svm import SMOSVM


def _blobs(seed=42, n=60):
    rng = np.random.default_rng(seed)
    x = np.vstack([
        rng.normal(loc=[0.0, 0.0], scale=1.0, size=(n, 2)),
        rng.normal(loc=[4.0, 3.0], scale=1.0, size=(n, 2)),
    ])
    y = np.array([0] * n + [1] * n)
    return x, y


def _circles(seed=7, n_per_class=100):
    rng = np.random.default_rng(seed)
    angles_in = rng.uniform(0, 2 * np.pi, n_per_class)
    r_in = rng.normal(loc=1.0, scale=0.15, size=n_per_class)
    inner = np.column_stack([r_in * np.cos(angles_in),
                             r_in * np.sin(angles_in)])
    angles_out = rng.uniform(0, 2 * np.pi, n_per_class)
    r_out = rng.normal(loc=3.0, scale=0.3, size=n_per_class)
    outer = np.column_stack([r_out * np.cos(angles_out),
                             r_out * np.sin(angles_out)])
    x = np.vstack([inner, outer])
    y = np.array([0] * n_per_class + [1] * n_per_class)
    perm = rng.permutation(len(y))
    return x[perm], y[perm]


def test_linear_kernel_accuracy_on_separable_blobs():
    x, y = _blobs()
    split = int(0.8 * len(y))
    model = SMOSVM(kernel="linear", C=1.0).fit(x[:split], y[:split])
    assert model.score(x[split:], y[split:]) >= 0.95


def test_rbf_kernel_accuracy_on_circles():
    x, y = _circles()
    split = int(0.8 * len(y))
    model = SMOSVM(kernel="rbf", C=1.0).fit(x[:split], y[:split])
    assert model.score(x[split:], y[split:]) >= 0.90


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="not fitted"):
        SMOSVM().predict(np.array([[0.0, 0.0]]))
    with pytest.raises(RuntimeError, match="not fitted"):
        SMOSVM().decision_function(np.array([[0.0, 0.0]]))


def test_invalid_kernel_raises():
    with pytest.raises(ValueError, match='kernel must be "linear" or "rbf"'):
        SMOSVM(kernel="poly")


def test_c_nonpositive_raises():
    with pytest.raises(ValueError, match="C must be"):
        SMOSVM(C=0)
    with pytest.raises(ValueError, match="C must be"):
        SMOSVM(C=-1.0)


def test_one_class_raises():
    x = np.array([[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="exactly 2 classes"):
        SMOSVM().fit(x, np.array([1, 1]))


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="same number of samples"):
        SMOSVM().fit(np.zeros((3, 2)), np.array([0, 1]))


def test_1d_x_raises():
    with pytest.raises(ValueError, match="2D"):
        SMOSVM().fit(np.array([0.0, 1.0, 2.0]), np.array([0, 1, 0]))


def test_decision_function_sign_agrees_with_predict():
    x, y = _blobs()
    model = SMOSVM(kernel="linear").fit(x, y)
    scores = model.decision_function(x)
    assert scores.shape == (len(y),)
    preds = np.where(scores >= 0, 1, 0)
    assert np.array_equal(preds, model.predict(x))


def test_support_vectors_are_subset_of_training_data():
    x, y = _circles()
    model = SMOSVM(kernel="rbf").fit(x, y)
    assert 0 < model.n_support_ < len(y)
    assert model.support_vectors_.shape[1] == 2
    assert model.alphas_.shape == (model.n_support_,)
    for sv in model.support_vectors_:
        assert any(np.allclose(sv, row) for row in x)


def test_score_returns_float_in_unit_interval():
    x, y = _blobs()
    model = SMOSVM(kernel="linear").fit(x, y)
    s = model.score(x, y)
    assert isinstance(s, float)
    assert 0.0 <= s <= 1.0
    assert s >= 0.95


def test_gamma_invalid_raises():
    with pytest.raises(ValueError, match="gamma must be"):
        SMOSVM(gamma="bogus")
    with pytest.raises(ValueError, match="gamma must be"):
        SMOSVM(gamma=0.0)
    with pytest.raises(ValueError, match="gamma must be"):
        SMOSVM(gamma=-1.0)


def test_minus_one_plus_one_labels_work():
    x, y = _blobs()
    y_signed = np.where(y == 0, -1, 1)
    model = SMOSVM(kernel="linear").fit(x, y_signed)
    assert set(model.predict(x)) <= {-1, 1}
    assert model.score(x, y_signed) >= 0.95


def test_invalid_tol_and_max_passes_raise():
    with pytest.raises(ValueError, match="tol must be"):
        SMOSVM(tol=0)
    with pytest.raises(ValueError, match="max_passes"):
        SMOSVM(max_passes=0)


def test_intercept_and_support_vector_labels():
    x, y = _blobs()
    model = SMOSVM(kernel="linear").fit(x, y)
    assert isinstance(model.intercept_, float)
    assert model.support_vector_labels_.shape == (model.n_support_,)
    assert set(model.support_vector_labels_) <= {0, 1}
    assert len(model.alphas_) == model.n_support_
