"""Tests for anisotropic_diffusion."""

import numpy as np
import pytest

from anisotropic_diffusion import (
    anisotropic_diffusion,
    edge_stopping_function,
    psnr,
)
from anisotropic_diffusion.demo import main as demo_main, make_test_image


def _noisy_image(seed=42, sigma=15.0):
    rng = np.random.default_rng(seed)
    clean = make_test_image()
    noisy = np.clip(clean + rng.normal(0.0, sigma, clean.shape), 0, 255)
    return clean, noisy


def test_constant_image_unchanged():
    image = np.full((16, 16), 128.0)
    assert np.allclose(anisotropic_diffusion(image, iterations=10), image)


def test_denoising_improves_psnr():
    clean, noisy = _noisy_image()
    denoised = anisotropic_diffusion(noisy, iterations=30, conductance=30.0)
    assert psnr(clean, denoised) > psnr(clean, noisy) + 3.0


def test_flat_region_noise_reduced():
    _, noisy = _noisy_image()
    denoised = anisotropic_diffusion(noisy, iterations=30, conductance=30.0)
    flat = (slice(0, 8), slice(0, 8))
    assert denoised[flat].std() < noisy[flat].std() / 5.0


def test_edges_preserved_better_than_blur():
    clean, noisy = _noisy_image()
    denoised = anisotropic_diffusion(noisy, iterations=30, conductance=30.0)
    yy, xx = np.mgrid[0:64, 0:64]
    dist = np.sqrt((yy - 20) ** 2 + (xx - 20) ** 2)
    mask = (dist >= 9) & (dist <= 11)
    grad = lambda img: np.abs(np.gradient(img)[0]) + np.abs(np.gradient(img)[1])
    assert grad(denoised)[mask].mean() > 0.8 * grad(noisy)[mask].mean()


def test_quadratic_mode_denoises():
    clean, noisy = _noisy_image()
    denoised = anisotropic_diffusion(
        noisy, iterations=30, conductance=30.0, mode="quadratic"
    )
    assert psnr(clean, denoised) > psnr(clean, noisy)


def test_more_iterations_smooth_more():
    _, noisy = _noisy_image()
    few = anisotropic_diffusion(noisy, iterations=5, conductance=30.0)
    many = anisotropic_diffusion(noisy, iterations=50, conductance=30.0)
    flat = (slice(0, 8), slice(0, 8))
    assert many[flat].std() < few[flat].std()


def test_edge_stopping_function():
    assert edge_stopping_function(0.0, 30.0) == pytest.approx(1.0)
    assert edge_stopping_function(30.0, 30.0, "exponential") == pytest.approx(
        np.exp(-1.0)
    )
    assert edge_stopping_function(30.0, 30.0, "quadratic") == pytest.approx(0.5)
    assert edge_stopping_function(300.0, 30.0) < edge_stopping_function(30.0, 30.0)
    with pytest.raises(ValueError, match="conductance"):
        edge_stopping_function(1.0, 0.0)
    with pytest.raises(ValueError, match="unknown mode"):
        edge_stopping_function(1.0, 30.0, mode="cubic")


def test_rgb_image():
    _, noisy = _noisy_image()
    rgb = np.stack([noisy] * 3, axis=2)
    out = anisotropic_diffusion(rgb, iterations=5)
    assert out.shape == rgb.shape
    assert np.all(np.isfinite(out))


def test_parameter_validation():
    image = make_test_image()
    with pytest.raises(ValueError, match="delta_t"):
        anisotropic_diffusion(image, delta_t=0.3)
    with pytest.raises(ValueError, match="delta_t"):
        anisotropic_diffusion(image, delta_t=0.0)
    with pytest.raises(ValueError, match="iterations"):
        anisotropic_diffusion(image, iterations=0)
    with pytest.raises(ValueError, match="conductance"):
        anisotropic_diffusion(image, conductance=-5.0)
    with pytest.raises(ValueError, match="unknown mode"):
        anisotropic_diffusion(image, mode="cubic")


def test_input_validation():
    with pytest.raises(ValueError, match="2D"):
        anisotropic_diffusion(np.zeros((4, 4, 4, 4)))
    with pytest.raises(ValueError, match="finite"):
        anisotropic_diffusion(np.array([[1.0, np.inf]]))


def test_demo_runs(capsys):
    demo_main()
    out = capsys.readouterr().out
    assert "PSNR denoised vs clean" in out
