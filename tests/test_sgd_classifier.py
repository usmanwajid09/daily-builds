import numpy as np
import pytest

from sgd_classifier.model import SGDClassifier


def _binary(seed=42, n=400):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, size=(n, 2))
    y = (x[:, 0] + 2.0 * x[:, 1] > 0).astype(int)
    return x, y


def _multiclass(seed=0, n=300):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]])
    x = np.vstack([rng.normal(c, 0.7, size=(n // 3, 2)) for c in centers])
    y = np.repeat([0, 1, 2], n // 3)
    return x, y


def test_log_loss_high_accuracy():
    x, y = _binary()
    m = SGDClassifier(loss="log_loss", eta0=0.5, n_epochs=30,
                      batch_size=32, random_state=0).fit(x, y)
    assert np.mean(m.predict(x) == y) >= 0.95


def test_hinge_high_accuracy():
    x, y = _binary()
    m = SGDClassifier(loss="hinge", eta0=0.5, n_epochs=30,
                      batch_size=32, random_state=0).fit(x, y)
    assert np.mean(m.predict(x) == y) >= 0.95


def test_multiclass_accuracy():
    x, y = _multiclass()
    m = SGDClassifier(loss="log_loss", eta0=0.5, n_epochs=30,
                      batch_size=32, random_state=0).fit(x, y)
    assert np.mean(m.predict(x) == y) >= 0.95
    assert m.coef_.shape == (3, 2)


def test_predict_proba_sums_to_one():
    x, y = _binary()
    m = SGDClassifier(loss="log_loss", eta0=0.5, n_epochs=20,
                      batch_size=32, random_state=0).fit(x, y)
    p = m.predict_proba(x)
    assert p.shape == (len(y), 2)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.all((p >= 0) & (p <= 1))


def test_predict_proba_rejected_for_hinge():
    x, y = _binary()
    m = SGDClassifier(loss="hinge", n_epochs=5, random_state=0).fit(x, y)
    with pytest.raises(ValueError, match="log_loss"):
        m.predict_proba(x)


def test_partial_fit_learns_online():
    x, y = _binary()
    m = SGDClassifier(loss="log_loss", eta0=0.5, batch_size=32, random_state=0)
    m.partial_fit(x[:32], y[:32], classes=np.array([0, 1]))
    for start in range(32, len(y), 32):
        m.partial_fit(x[start:start + 32], y[start:start + 32])
    assert np.mean(m.predict(x) == y) >= 0.90


def test_partial_fit_requires_classes_first_call():
    x, y = _binary()
    m = SGDClassifier()
    with pytest.raises(ValueError, match="classes"):
        m.partial_fit(x[:10], y[:10])


def test_partial_fit_rejects_unseen_class():
    x, y = _binary()
    m = SGDClassifier()
    m.partial_fit(x[:32], y[:32], classes=np.array([0, 1]))
    with pytest.raises(ValueError, match="not seen"):
        m.partial_fit(x[:5], np.array([2, 2, 2, 2, 2]))


def test_invalid_loss():
    with pytest.raises(ValueError, match="loss"):
        SGDClassifier(loss="squared")


def test_invalid_hyperparameters():
    with pytest.raises(ValueError):
        SGDClassifier(alpha=-0.1)
    with pytest.raises(ValueError):
        SGDClassifier(eta0=0)
    with pytest.raises(ValueError):
        SGDClassifier(n_epochs=0)
    with pytest.raises(ValueError):
        SGDClassifier(batch_size=0)
    with pytest.raises(ValueError):
        SGDClassifier(learning_rate="adaptive")


def test_single_class_raises():
    x = np.random.default_rng(0).normal(0, 1, size=(20, 2))
    with pytest.raises(ValueError, match="at least 2 classes"):
        SGDClassifier().fit(x, np.zeros(20, dtype=int))


def test_length_mismatch_raises():
    x, y = _binary()
    with pytest.raises(ValueError, match="inconsistent lengths"):
        SGDClassifier().fit(x, y[:-1])


def test_non_finite_X_raises():
    x, y = _binary()
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        SGDClassifier().fit(x, y)


def test_predict_before_fit_raises():
    x, _ = _binary()
    with pytest.raises(ValueError, match="not fitted"):
        SGDClassifier().predict(x)


def test_constant_learning_rate_works():
    x, y = _binary()
    m = SGDClassifier(loss="log_loss", eta0=0.1, learning_rate="constant",
                      n_epochs=30, batch_size=32, random_state=0).fit(x, y)
    assert np.mean(m.predict(x) == y) >= 0.90


def test_score_method():
    x, y = _binary()
    m = SGDClassifier(loss="log_loss", eta0=0.5, n_epochs=20,
                      batch_size=32, random_state=0).fit(x, y)
    assert 0.9 <= m.score(x, y) <= 1.0


def test_loss_decreases_with_epochs():
    x, y = _binary()
    m1 = SGDClassifier(loss="log_loss", eta0=0.5, n_epochs=1,
                       batch_size=32, random_state=0).fit(x, y)
    m2 = SGDClassifier(loss="log_loss", eta0=0.5, n_epochs=30,
                       batch_size=32, random_state=0).fit(x, y)
    assert m2.loss_ < m1.loss_
