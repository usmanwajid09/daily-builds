"""Tests for vae_from_scratch."""

import numpy as np
import pytest

from vae_from_scratch.model import VAE, make_blobs_2d


def test_make_blobs_shapes_and_centres():
    X, centres = make_blobs_2d(n=300, seed=0)
    assert X.shape == (300, 2)
    assert centres.shape == (3, 2)
    dists = np.min(
        np.linalg.norm(X[:, None, :] - centres[None, :, :], axis=2), axis=1)
    assert dists.mean() < 1.0  # points cluster around the centres
    with pytest.raises(ValueError):
        make_blobs_2d(n=0)


def test_encode_decode_reconstruct_shapes():
    vae = VAE(seed=0)
    X, _ = make_blobs_2d(n=16, seed=1)
    mu, logvar = vae.encode(X)
    assert mu.shape == (16, 2) and logvar.shape == (16, 2)
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(logvar))
    assert vae.decode(np.zeros((5, 2))).shape == (5, 2)
    assert vae.reconstruct(X).shape == (16, 2)
    assert vae.sample(7, seed=2).shape == (7, 2)


def test_kl_term_is_non_negative():
    vae = VAE(seed=0)
    X, _ = make_blobs_2d(n=64, seed=2)
    _, _, kl = vae.loss_terms(X)
    assert kl >= 0


def test_gradients_match_numerical():
    vae = VAE(seed=0)
    X, _ = make_blobs_2d(n=8, seed=0)
    rng = np.random.default_rng(123)
    eps = rng.normal(size=(8, 2))
    _, _, _, grads = vae.loss_and_grads(X, eps=eps)
    e = 1e-5
    for key in vae.params:
        param = vae.params[key]
        flat = param.ravel()
        for j in (0, param.size // 2, param.size - 1):
            orig = flat[j]
            flat[j] = orig + e
            loss_plus, _, _, _ = vae.loss_and_grads(X, eps=eps)
            flat[j] = orig - e
            loss_minus, _, _, _ = vae.loss_and_grads(X, eps=eps)
            flat[j] = orig
            numerical = (loss_plus - loss_minus) / (2 * e)
            analytic = grads[key].ravel()[j]
            assert abs(numerical - analytic) <= 1e-4 * max(1.0, abs(numerical))


def test_training_reduces_reconstruction_error():
    X, centres = make_blobs_2d(n=600, seed=0)
    vae = VAE(seed=0)
    _, recon_before, _ = vae.loss_terms(X)
    losses = vae.fit(X, epochs=150, batch_size=64, lr=0.005)
    _, recon_after, kl_after = vae.loss_terms(X)
    assert losses[-1] < losses[0]
    assert recon_after < recon_before / 5
    assert recon_after < 1.0
    assert kl_after >= 0


def test_samples_land_near_blobs_and_differ_from_inputs():
    X, centres = make_blobs_2d(n=600, seed=0)
    vae = VAE(seed=0)
    vae.fit(X, epochs=150, batch_size=64, lr=0.005)
    samples = vae.sample(200, seed=1)
    dists = np.min(
        np.linalg.norm(samples[:, None, :] - centres[None, :, :], axis=2),
        axis=1)
    assert dists.mean() < 1.2
    assert (dists < 1.0).mean() > 0.5
    nearest = np.min(
        np.linalg.norm(samples[:, None, :] - X[None, :, :], axis=2), axis=1)
    assert np.all(nearest > 0)  # no sample copies a training point


def test_input_validation():
    with pytest.raises(ValueError):
        VAE(input_dim=0)
    with pytest.raises(ValueError):
        VAE(latent_dim=-1)
    vae = VAE(seed=0)
    with pytest.raises(ValueError):
        vae.encode(np.zeros((4, 3)))  # wrong input dim
    with pytest.raises(ValueError):
        vae.encode(np.zeros((0, 2)))  # empty batch
    with pytest.raises(ValueError):
        vae.decode(np.zeros((4, 3)))  # wrong latent dim
    with pytest.raises(ValueError):
        vae.sample(0)
    with pytest.raises(ValueError):
        vae.fit(np.zeros((8, 2)), epochs=0)
    with pytest.raises(ValueError):
        vae.fit(np.zeros((8, 2)), lr=0)
    with pytest.raises(ValueError):
        vae.loss_and_grads(np.zeros((4, 2)), eps=np.zeros((3, 2)))
