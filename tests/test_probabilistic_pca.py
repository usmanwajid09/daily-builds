import numpy as np
import pytest
from probabilistic_pca.probabilistic_pca import ProbabilisticPCA


def make_data(seed=0, n=300, d=5, q=2, noise=0.3):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(d, q))
    Z = rng.normal(size=(n, q))
    X = Z @ W.T + rng.normal(scale=noise, size=(n, d))
    return X, W, Z


def test_transform_shape():
    X, _, _ = make_data()
    Z = ProbabilisticPCA(n_components=2).fit(X).transform(X)
    assert Z.shape == (len(X), 2) and np.all(np.isfinite(Z))


def test_recovers_noise_variance():
    X, _, _ = make_data(noise=0.3)
    m = ProbabilisticPCA(n_components=2).fit(X)
    assert m.noise_variance_ == pytest.approx(0.09, rel=0.35)


def test_log_likelihood_improves_during_em():
    X, _, _ = make_data()
    m = ProbabilisticPCA(n_components=2).fit(X)
    hist = m.log_likelihood_history_
    assert hist[-1] >= hist[0] - 1e-9
    assert np.all(np.diff(hist) >= -1e-6)  # EM is monotone


def test_reconstruction_beats_mean_baseline():
    X, _, _ = make_data()
    m = ProbabilisticPCA(n_components=2).fit(X)
    recon_mse = np.mean((X - m.reconstruct(X)) ** 2)
    mean_mse = np.mean((X - X.mean(axis=0)) ** 2)
    assert recon_mse < 0.3 * mean_mse


def test_more_components_better_likelihood():
    X, _, _ = make_data()
    ll1 = ProbabilisticPCA(n_components=1).fit(X).log_likelihood(X)
    ll2 = ProbabilisticPCA(n_components=2).fit(X).log_likelihood(X)
    assert ll2 > ll1


def test_score_samples_matches_log_likelihood():
    X, _, _ = make_data()
    m = ProbabilisticPCA(n_components=2).fit(X)
    assert np.mean(m.score_samples(X)) == pytest.approx(m.log_likelihood(X))
    assert m.score(X) == pytest.approx(m.log_likelihood(X))


def test_outliers_have_lower_likelihood():
    X, _, _ = make_data()
    m = ProbabilisticPCA(n_components=2).fit(X)
    outlier = X.mean(axis=0, keepdims=True) + 20
    assert m.score_samples(outlier)[0] < np.median(m.score_samples(X))


def test_latent_subspace_alignment():
    X, W_true, _ = make_data()
    m = ProbabilisticPCA(n_components=2).fit(X)
    # Principal angles via SVD of orthonormal bases.
    Qa, _ = np.linalg.qr(W_true)
    Qb, _ = np.linalg.qr(m.W_)
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    assert np.all(s > 0.9)


def test_inverse_transform_round_trip_shape():
    X, _, _ = make_data()
    m = ProbabilisticPCA(n_components=3).fit(X)
    assert m.inverse_transform(m.transform(X)).shape == X.shape
    assert m.components_.shape == (3, 5)


def test_mean_recovered():
    X, _, _ = make_data()
    X = X + np.array([5.0, -3, 0, 1, 2])
    m = ProbabilisticPCA(n_components=2).fit(X)
    assert np.allclose(m.mean_, X.mean(axis=0))


def test_invalid_hyperparams():
    for kwargs in ({"n_components": 0}, {"max_iter": 0}, {"tol": 0}):
        with pytest.raises(ValueError):
            ProbabilisticPCA(**kwargs)


def test_invalid_inputs():
    X, _, _ = make_data()
    with pytest.raises(ValueError):
        ProbabilisticPCA(n_components=5).fit(X)  # q >= d
    with pytest.raises(ValueError):
        ProbabilisticPCA().fit(X.ravel())
    with pytest.raises(ValueError):
        ProbabilisticPCA().fit(np.full_like(X, np.nan))


def test_use_before_fit_and_wrong_features():
    X, _, _ = make_data()
    with pytest.raises(ValueError):
        ProbabilisticPCA().transform(X)
    m = ProbabilisticPCA(n_components=2).fit(X)
    with pytest.raises(ValueError):
        m.transform(np.zeros((3, 9)))
    with pytest.raises(ValueError):
        m.inverse_transform(np.zeros((3, 4)))
