"""Tests for super_resolution_simple."""

import numpy as np
import pytest

from super_resolution_simple import (
    psnr,
    sharpen,
    super_resolve,
    upsample_bilinear,
)
from super_resolution_simple.demo import downsample_area, make_test_image


def test_upsample_scale2_shape_and_dtype():
    image = np.arange(16, dtype=float).reshape(4, 4)
    out = upsample_bilinear(image, 2)
    assert out.shape == (8, 8)
    assert out.dtype == np.float64


def test_upsample_scale3_shape():
    image = np.arange(25, dtype=float).reshape(5, 5)
    out = upsample_bilinear(image, 3)
    assert out.shape == (15, 15)


def test_upsample_rgb_shape():
    image = np.random.default_rng(0).random((6, 8, 3)) * 255.0
    out = upsample_bilinear(image, 2)
    assert out.shape == (12, 16, 3)


def test_upsample_constant_image_unchanged():
    image = np.full((5, 5), 123.0)
    out = upsample_bilinear(image, 2)
    assert np.allclose(out, 123.0)


def test_super_resolve_shape():
    low = np.random.default_rng(1).random((16, 16)) * 255.0
    out = super_resolve(low, scale=2, iterations=2)
    assert out.shape == (32, 32)


def test_super_resolve_beats_bilinear_psnr():
    original = make_test_image(32)
    low = downsample_area(original, 2)
    bilinear = upsample_bilinear(low, 2)
    restored = super_resolve(low, scale=2, iterations=2)
    assert psnr(original, restored) > psnr(original, bilinear) + 0.5


def test_super_resolve_scale3_beats_bilinear():
    original = make_test_image(30)
    low = original.reshape(10, 3, 10, 3).mean(axis=(1, 3))  # 30x30 -> 10x10
    bilinear = upsample_bilinear(low, 3)
    restored = super_resolve(low, scale=3, iterations=2)
    assert restored.shape == (30, 30)
    assert psnr(original, restored) > psnr(original, bilinear)


def test_sharpen_increases_edge_contrast():
    image = np.zeros((9, 9))
    image[:, 5:] = 200.0  # sharp vertical step edge
    sharp = sharpen(image, amount=1.0)
    # Pixel just inside the bright side gets brighter, just outside darker.
    assert sharp[4, 5] > image[4, 5]
    assert sharp[4, 4] < image[4, 4]
    # Flat areas are untouched by unsharp masking.
    assert np.allclose(sharp[4, 0], 0.0)
    assert np.allclose(sharp[4, 8], 200.0)


def test_sharpen_zero_amount_is_identity():
    image = np.random.default_rng(2).random((8, 8)) * 255.0
    assert np.allclose(sharpen(image, amount=0), image)


def test_psnr_identical_images_is_inf():
    image = np.random.default_rng(3).random((8, 8)) * 255.0
    assert psnr(image, image) == float("inf")


def test_psnr_known_value():
    a = np.zeros((4, 4))
    # peak = 25.5, mse = 25.5**2 -> 0 dB
    assert psnr(a, np.full((4, 4), 25.5)) == pytest.approx(0.0)
    # peak = 255, mse = 255**2 -> 0 dB
    assert psnr(a, np.full((4, 4), 255.0)) == pytest.approx(0.0)
    # peak = 255, mse = 25.5**2 -> 10*log10(255**2 / 25.5**2) = 20 dB
    assert psnr(np.full((4, 4), 255.0), np.full((4, 4), 229.5)) == pytest.approx(20.0)


def test_psnr_shape_mismatch_raises():
    with pytest.raises(ValueError):
        psnr(np.zeros((4, 4)), np.zeros((4, 5)))


def test_invalid_1d_array_raises():
    with pytest.raises(ValueError):
        upsample_bilinear(np.zeros(10), 2)
    with pytest.raises(ValueError):
        super_resolve(np.zeros(10), scale=2)
    with pytest.raises(ValueError):
        sharpen(np.zeros(10))


def test_invalid_empty_array_raises():
    with pytest.raises(ValueError):
        upsample_bilinear(np.zeros((0, 5)), 2)
    with pytest.raises(ValueError):
        super_resolve(np.zeros((0, 0)), scale=2)


def test_invalid_scale_raises():
    image = np.zeros((4, 4))
    with pytest.raises(ValueError):
        upsample_bilinear(image, 1)
    with pytest.raises(ValueError):
        upsample_bilinear(image, 0)
    with pytest.raises(ValueError):
        upsample_bilinear(image, 2.0)
    with pytest.raises(ValueError):
        upsample_bilinear(image, "2")
    with pytest.raises(ValueError):
        super_resolve(image, scale=1)


def test_invalid_iterations_raises():
    image = np.zeros((4, 4))
    with pytest.raises(ValueError):
        super_resolve(image, scale=2, iterations=0)
    with pytest.raises(ValueError):
        super_resolve(image, scale=2, iterations=-1)
    with pytest.raises(ValueError):
        super_resolve(image, scale=2, iterations=1.5)


def test_invalid_nonfinite_raises():
    image = np.zeros((4, 4))
    image[0, 0] = np.nan
    with pytest.raises(ValueError):
        upsample_bilinear(image, 2)
    image[0, 0] = np.inf
    with pytest.raises(ValueError):
        super_resolve(image, scale=2)
