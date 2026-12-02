"""Tests for richardson_lucy_deconvolution."""

import numpy as np
import pytest

from richardson_lucy_deconvolution import (
    apply_blur,
    make_gaussian_psf,
    make_motion_psf,
    psnr,
    richardson_lucy,
)
from richardson_lucy_deconvolution.demo import main as demo_main, make_test_image


def test_gaussian_psf_properties():
    psf = make_gaussian_psf(size=15, sigma=2.0)
    assert psf.shape == (15, 15)
    assert psf.sum() == pytest.approx(1.0)
    assert np.all(psf >= 0)
    assert psf[7, 7] == psf.max()
    assert np.allclose(psf, psf[::-1, ::-1])
    with pytest.raises(ValueError, match="odd"):
        make_gaussian_psf(size=14)
    with pytest.raises(ValueError, match="positive"):
        make_gaussian_psf(size=15, sigma=0.0)


def test_motion_psf_properties():
    psf = make_motion_psf(length=15, angle_degrees=0.0)
    assert psf.shape == (15, 15)
    assert psf.sum() == pytest.approx(1.0)
    assert np.all(psf >= 0)
    # Horizontal motion: only the middle row is non-zero.
    assert np.all(psf[:7, :] == 0) and np.all(psf[8:, :] == 0)
    with pytest.raises(ValueError, match="odd"):
        make_motion_psf(length=10)


def test_blur_of_constant_image_is_constant():
    image = np.full((32, 32), 128.0)
    psf = make_gaussian_psf(size=9, sigma=1.5)
    blurred = apply_blur(image, psf)
    assert np.allclose(blurred, image, atol=1e-8)


def test_blur_reduces_sharpness():
    sharp = make_test_image()
    psf = make_gaussian_psf(size=15, sigma=2.0)
    blurred = apply_blur(sharp, psf)
    # The flat disc centre stays 200, but blur spreads energy across edges.
    assert blurred.max() <= sharp.max()
    assert blurred[8, 20] > 0.0  # outside the disc, sharp is 0 here
    assert blurred[8, 20] < sharp[10, 20]
    assert psnr(sharp, blurred) < 30.0


def test_rl_recovers_sharpness():
    sharp = make_test_image()
    psf = make_gaussian_psf(size=15, sigma=2.0)
    blurred = apply_blur(sharp, psf)
    restored = richardson_lucy(blurred, psf, iterations=30)
    assert restored.shape == sharp.shape
    assert np.all(restored >= 0)
    assert psnr(sharp, restored) > psnr(sharp, blurred) + 2.0


def test_more_iterations_improve_recovery():
    sharp = make_test_image()
    psf = make_gaussian_psf(size=15, sigma=2.0)
    blurred = apply_blur(sharp, psf)
    few = richardson_lucy(blurred, psf, iterations=5)
    many = richardson_lucy(blurred, psf, iterations=30)
    assert psnr(sharp, many) > psnr(sharp, few)


def test_rl_with_motion_psf():
    sharp = make_test_image()
    psf = make_motion_psf(length=9, angle_degrees=0.0)
    blurred = apply_blur(sharp, psf)
    restored = richardson_lucy(blurred, psf, iterations=30)
    assert psnr(sharp, restored) > psnr(sharp, blurred)


def test_rgb_image():
    sharp = make_test_image()
    rgb = np.stack([sharp] * 3, axis=2)
    psf = make_gaussian_psf(size=9, sigma=1.5)
    blurred = apply_blur(rgb, psf)
    restored = richardson_lucy(blurred, psf, iterations=10)
    assert restored.shape == rgb.shape
    assert np.all(restored >= 0)


def test_parameter_validation():
    sharp = make_test_image()
    psf = make_gaussian_psf(size=9, sigma=1.5)
    with pytest.raises(ValueError, match="iterations"):
        richardson_lucy(sharp, psf, iterations=0)
    with pytest.raises(ValueError, match="odd dimensions"):
        richardson_lucy(sharp, np.ones((4, 4)) / 16.0)
    with pytest.raises(ValueError, match="negative"):
        richardson_lucy(sharp, np.array([[-1.0, 2.0, 0.0]] * 3))
    with pytest.raises(ValueError, match="positive value"):
        richardson_lucy(np.zeros((8, 8)), psf)


def test_input_validation():
    psf = make_gaussian_psf(size=9, sigma=1.5)
    with pytest.raises(ValueError, match="2D"):
        richardson_lucy(np.zeros((4, 4, 4, 4)), psf)
    with pytest.raises(ValueError, match="finite"):
        richardson_lucy(np.array([[1.0, np.nan]]), psf)


def test_demo_runs(capsys):
    demo_main()
    out = capsys.readouterr().out
    assert "PSNR after 30 RL iterations" in out
