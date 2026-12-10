import numpy as np
import pytest
from regressor_chain.regressor_chain import RegressorChain


def make_data(seed=0, n=300):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y1 = X @ [1.0, -2.0, 0.5, 0.0] + 3.0 + rng.normal(scale=0.2, size=n)
    y2 = 0.8 * y1 + X @ [0.0, 0.0, 1.0, -1.0] + rng.normal(scale=0.2, size=n)
    y3 = -0.5 * y2 + 0.3 * y1 + 2.0 + rng.normal(scale=0.2, size=n)
    return X, np.column_stack([y1, y2, y3])


def test_high_score():
    X, Y = make_data()
    assert RegressorChain().fit(X, Y).score(X, Y) > 0.95


def test_predict_shape():
    X, Y = make_data()
    pred = RegressorChain().fit(X, Y).predict(X[:7])
    assert pred.shape == (7, 3)


def test_coef_lengths_grow_along_chain():
    X, Y = make_data()
    m = RegressorChain().fit(X, Y)
    assert [len(c) for c in m.coefs_] == [4, 5, 6]
    assert len(m.intercepts_) == 3


def test_chain_uses_earlier_target():
    X, Y = make_data()
    m = RegressorChain(alpha=0.01).fit(X, Y)
    # y2's link: last coefficient multiplies y1, true weight 0.8.
    assert m.coefs_[1][-1] == pytest.approx(0.8, abs=0.15)


def test_custom_order():
    X, Y = make_data()
    m = RegressorChain(order=[2, 0, 1]).fit(X, Y)
    assert m.order_ == [2, 0, 1]
    assert m.predict(X[:3]).shape == (3, 3)
    assert m.score(X, Y) > 0.8


def test_single_target_1d_y():
    X, Y = make_data()
    m = RegressorChain().fit(X, Y[:, 0])
    assert m.predict(X[:5]).shape == (5, 1)
    assert m.score(X, Y[:, 0]) > 0.95


def test_alpha_shrinks_coefs():
    X, Y = make_data()
    small = RegressorChain(alpha=0.01).fit(X, Y)
    big = RegressorChain(alpha=1000.0).fit(X, Y)
    assert np.linalg.norm(big.coefs_[0]) < np.linalg.norm(small.coefs_[0])


def test_deterministic():
    X, Y = make_data()
    a = RegressorChain().fit(X, Y).predict(X[:5])
    b = RegressorChain().fit(X, Y).predict(X[:5])
    assert np.allclose(a, b)


def test_invalid_orders():
    X, Y = make_data()
    for bad in ([0, 1], [0, 1, 1], [0, 1, 3], [0, 1, -1], [0.0, 1, 2]):
        with pytest.raises(ValueError, match="permutation"):
            RegressorChain(order=bad).fit(X, Y)


def test_rejects_bad_shapes():
    X, Y = make_data()
    with pytest.raises(ValueError):
        RegressorChain().fit(X, Y[:-1])
    with pytest.raises(ValueError):
        RegressorChain().fit(X.ravel(), Y)


def test_rejects_non_finite():
    X, Y = make_data()
    Y[0, 0] = np.inf
    with pytest.raises(ValueError):
        RegressorChain().fit(X, Y)


def test_predict_before_fit():
    with pytest.raises(ValueError, match="not fitted"):
        RegressorChain().predict(np.ones((2, 4)))


def test_feature_and_target_mismatch():
    X, Y = make_data()
    m = RegressorChain().fit(X, Y)
    with pytest.raises(ValueError, match="features"):
        m.predict(np.ones((2, 3)))
    with pytest.raises(ValueError, match="targets"):
        m.score(X, Y[:, :2])


def test_bad_alpha():
    with pytest.raises(ValueError):
        RegressorChain(alpha=-1.0)


def test_held_out_generalisation():
    X, Y = make_data(seed=1, n=400)
    m = RegressorChain().fit(X[:300], Y[:300])
    assert m.score(X[300:], Y[300:]) > 0.9
