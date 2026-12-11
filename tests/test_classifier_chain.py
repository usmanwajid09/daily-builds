import numpy as np
import pytest
from classifier_chain.classifier_chain import ClassifierChain


def make_data(seed=0, n=600):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y0 = (X[:, 0] + X[:, 1] + rng.normal(0, 0.5, n) > 0).astype(float)
    y1 = (2 * y0 - 1 + 0.5 * X[:, 2] + rng.normal(0, 0.5, n) > 0).astype(float)
    y2 = (2 * y1 - 1 - 0.5 * X[:, 3] + rng.normal(0, 0.5, n) > 0).astype(float)
    return X, np.column_stack([y0, y1, y2])


def test_subset_accuracy():
    X, Y = make_data()
    m = ClassifierChain().fit(X[:400], Y[:400])
    assert m.score(X[400:], Y[400:]) > 0.7


def test_hamming_loss_low():
    X, Y = make_data()
    m = ClassifierChain().fit(X[:400], Y[:400])
    assert m.hamming_loss(X[400:], Y[400:]) < 0.20


def test_predict_shape_and_binary():
    X, Y = make_data()
    pred = ClassifierChain().fit(X, Y).predict(X[:9])
    assert pred.shape == (9, 3)
    assert set(np.unique(pred)) <= {0, 1}


def test_proba_shape_and_range():
    X, Y = make_data()
    proba = ClassifierChain().fit(X, Y).predict_proba(X[:9])
    assert proba.shape == (9, 3)
    assert np.all((proba >= 0) & (proba <= 1))


def test_chain_grows_feature_space():
    X, Y = make_data()
    m = ClassifierChain().fit(X, Y)
    # intercept + 4 features, then +1 label each step
    assert [len(c) for c in m.coefs_] == [5, 6, 7]
    assert m.n_labels_ == 3


def test_custom_order():
    X, Y = make_data()
    m = ClassifierChain(order=[2, 0, 1]).fit(X[:400], Y[:400])
    assert m.order_.tolist() == [2, 0, 1]
    assert m.score(X[400:], Y[400:]) > 0.5


def test_uses_label_correlation():
    # y1 is an exact copy of y0 and unrelated to X beyond y0's signal:
    # the chain should learn a large weight on the previous label.
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 3))
    y0 = (X[:, 0] + rng.normal(0, 0.3, 500) > 0).astype(float)
    Y = np.column_stack([y0, y0])
    m = ClassifierChain().fit(X, Y)
    assert m.coefs_[1][-1] > 2.0  # weight on appended y0
    assert m.score(X, Y) > 0.9


def test_constant_label_handled():
    X, Y = make_data()
    Y = np.column_stack([Y, np.ones(len(Y))])
    m = ClassifierChain().fit(X, Y)
    assert np.all(m.predict(X[:20])[:, 3] == 1)


def test_alpha_validation():
    with pytest.raises(ValueError, match="alpha"):
        ClassifierChain(alpha=0)


def test_order_validation():
    X, Y = make_data()
    with pytest.raises(ValueError, match="permutation"):
        ClassifierChain(order=[0, 0, 1]).fit(X, Y)
    with pytest.raises(ValueError, match="permutation"):
        ClassifierChain(order=[0, 1]).fit(X, Y)


def test_non_binary_Y_rejected():
    X, Y = make_data()
    Y[0, 0] = 2
    with pytest.raises(ValueError, match="binary"):
        ClassifierChain().fit(X, Y)


def test_shape_validation():
    X, Y = make_data()
    with pytest.raises(ValueError):
        ClassifierChain().fit(X, Y[:, 0])
    with pytest.raises(ValueError):
        ClassifierChain().fit(X, Y[:-1])


def test_predict_before_fit_and_wrong_features():
    with pytest.raises(ValueError, match="not fitted"):
        ClassifierChain().predict(np.ones((2, 4)))
    X, Y = make_data()
    m = ClassifierChain().fit(X, Y)
    with pytest.raises(ValueError, match="features"):
        m.predict(np.ones((2, 3)))


def test_score_wrong_label_count():
    X, Y = make_data()
    m = ClassifierChain().fit(X, Y)
    with pytest.raises(ValueError, match="labels"):
        m.score(X, np.column_stack([Y, Y[:, 0]]))
