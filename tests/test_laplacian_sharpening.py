"""Tests for laplacian_sharpening."""

import numpy as np
import pytest

from laplacian_sharpening import (
    laplacian_response,
    laplacian_sharpen,
    mean_abs_laplacian,
    psnr,
)
from laplacian_sharpening.demo import gaussian_blur, main as demo_main, make_test_image


def test_constant_image_has_zero_response():
    image = np.full((16, 16), 128.0)
    assert np.allclose(laplacian_response(image), 0.0, atol=1e-10)
    assert np.allclose(laplacian_sharpen(image), image)


def test_sharpening_boosts_sharpness_after_blur():
    sharp = make_test_image()
    blurred = gaussian_blur(sharp)
    sharpened = laplacian_sharpen(blurred, strength=1.0)
    assert mean_abs_laplacian(sharpened) > mean_abs_laplacian(blurred)
    assert psnr(sharp, sharpened) > psnr(sharp, blurred)


def test_strength_zero_is_identity():
    image = make_test_image()
    assert np.allclose(laplacian_sharpen(image, strength=0.0), image)


def test_stronger_strength_sharpens_more():
    sharp = make_test_image()
    blurred = gaussian_blur(sharp)
    mild = laplacian_sharpen(blurred, strength=0.5)
    strong = laplacian_sharpen(blurred, strength=1.5)
    assert mean_abs_laplacian(strong) > mean_abs_laplacian(mild)


def test_rgb_image_keeps_shape_and_range():
    image = make_test_image()
    rgb = np.stack([image, image * 0.8, image * 0.6], axis=2)
    out = laplacian_sharpen(rgb, strength=0.8)
    assert out.shape == rgb.shape
    assert out.min() >= 0.0 and out.max() <= 255.0


def test_four_neighbour_kernel():
    image = make_test_image()
    out = laplacian_sharpen(image, kernel="4-neighbour")
    assert out.shape == image.shape
    assert np.all(np.isfinite(out))


def test_unknown_kernel_raises():
    with pytest.raises(ValueError, match="unknown kernel"):
        laplacian_response(make_test_image(), kernel="diagonal")


def test_negative_strength_raises():
    with pytest.raises(ValueError, match="strength"):
        laplacian_sharpen(make_test_image(), strength=-1.0)


def test_validation_errors():
    with pytest.raises(ValueError, match="2D"):
        laplacian_sharpen(np.zeros((4, 4, 4, 4)))
    with pytest.raises(ValueError, match="empty"):
        laplacian_sharpen(np.zeros((0, 0)))
    with pytest.raises(ValueError, match="finite"):
        laplacian_sharpen(np.array([[1.0, np.nan]]))
    with pytest.raises(ValueError, match="3 channels"):
        laplacian_sharpen(np.zeros((4, 4, 4)))


def test_psnr():
    image = make_test_image()
    assert psnr(image, image) == float("inf")
    noisy = image + 10.0
    value = psnr(image, noisy)
    assert 20.0 < value < 40.0
    with pytest.raises(ValueError, match="same shape"):
        psnr(image, np.zeros((8, 8)))


def test_demo_runs(capsys):
    demo_main()
    out = capsys.readouterr().out
    assert "PSNR sharpened vs sharp" in out
