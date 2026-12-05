"""Tests for ssim_metric."""

import numpy as np
import pytest

from ssim_metric.ssim import (
    compare_images,
    gaussian_kernel_1d,
    multiscale_ssim,
    psnr,
    ssim,
    ssim_map,
)
from ssim_metric.demo import box_blur, make_test_image


def _rng_image(seed=0, shape=(64, 64)):
    rng = np.random.default_rng(seed)
    return rng.random(shape) * 255.0


def _noisy(image, sigma, seed=1):
    rng = np.random.default_rng(seed)
    return np.clip(image + rng.normal(0.0, sigma, image.shape), 0, 255)


def test_identical_images_ssim_one_and_psnr_inf():
    image = make_test_image()
    assert ssim(image, image) == pytest.approx(1.0)
    assert psnr(image, image) == float("inf")


def test_ssim_is_symmetric():
    a = _rng_image()
    b = _noisy(a, 10.0)
    assert ssim(a, b) == pytest.approx(ssim(b, a))


def test_ssim_decreases_with_more_noise():
    image = make_test_image()
    assert ssim(image, _noisy(image, 5.0)) > ssim(image, _noisy(image, 30.0))


def test_psnr_decreases_with_more_noise():
    image = make_test_image()
    assert psnr(image, _noisy(image, 5.0)) > psnr(image, _noisy(image, 30.0))


def test_blurred_and_noisy_both_below_one():
    image = make_test_image()
    assert ssim(image, _noisy(image, 15.0)) < 1.0
    assert ssim(image, box_blur(image, size=5)) < 1.0
    # A mild blur preserves structure better than strong noise.
    assert ssim(image, box_blur(image, size=5)) > ssim(image, _noisy(image, 15.0))


def test_mismatched_shapes_raise_value_error():
    a = np.zeros((10, 10))
    b = np.zeros((10, 11))
    with pytest.raises(ValueError):
        ssim(a, b)
    with pytest.raises(ValueError):
        psnr(a, b)
    with pytest.raises(ValueError):
        ssim_map(a, b)


def test_ssim_map_shape_matches_input():
    a = _rng_image(shape=(37, 53))
    b = _noisy(a, 10.0)
    result = ssim_map(a, b)
    assert result.shape == a.shape
    assert np.isfinite(result).all()
    assert result.min() >= -1.0 and result.max() <= 1.0


def test_gaussian_kernel_sums_to_one():
    kernel = gaussian_kernel_1d(11, 1.5)
    assert len(kernel) == 11
    assert kernel.sum() == pytest.approx(1.0)
    assert (kernel > 0).all()
    # Symmetric, peak in the middle.
    assert kernel[5] == kernel.max()
    assert kernel[0] == pytest.approx(kernel[-1])


def test_multiscale_ssim_identical_is_one():
    image = make_test_image()
    assert multiscale_ssim(image, image) == pytest.approx(1.0)
    assert multiscale_ssim(image, image, levels=5) == pytest.approx(1.0)


def test_compare_images_returns_all_three_keys():
    image = make_test_image()
    result = compare_images(image, _noisy(image, 10.0))
    assert set(result) == {"ssim", "psnr", "msssim"}
    assert 0.0 < result["ssim"] < 1.0
    assert 0.0 < result["psnr"] < 100.0
    assert 0.0 < result["msssim"] < 1.0
