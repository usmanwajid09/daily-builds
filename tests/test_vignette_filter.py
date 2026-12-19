"""Tests for vignette_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from vignette_filter.vignette_filter import (
    apply_vignette,
    make_test_image,
    vignette_mask,
)


def test_mask_centre_and_corners_exact():
    mask = vignette_mask(65, 65, strength=0.6, falloff=2.0)
    assert mask[32, 32] == pytest.approx(1.0)
    for corner in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        assert mask[corner] == pytest.approx(0.4)


def test_mask_range_and_symmetry():
    mask = vignette_mask(48, 64, strength=0.8, falloff=1.5)
    assert mask.min() >= 0.2 - 1e-12 and mask.max() <= 1.0
    assert np.allclose(mask, mask[::-1, :])
    assert np.allclose(mask, mask[:, ::-1])


def test_mask_monotonic_from_centre():
    mask = vignette_mask(65, 65, strength=0.6)
    row = mask[32, 32:]  # centre to right edge
    assert np.all(np.diff(row) <= 0)
    assert row[0] > row[-1]


def test_strength_zero_is_identity():
    image = make_test_image(32, 24)
    assert np.allclose(apply_vignette(image, strength=0.0), image)
    assert (vignette_mask(10, 10, strength=0.0) == 1.0).all()


def test_strength_one_black_corners():
    image = np.ones((65, 65, 3))
    out = apply_vignette(image, strength=1.0)
    assert out[0, 0].max() == pytest.approx(0.0)
    assert out[32, 32] == pytest.approx([1.0, 1.0, 1.0])


def test_centre_pixel_unchanged():
    image = make_test_image(65, 65)
    out = apply_vignette(image, strength=0.9, falloff=1.0)
    assert np.allclose(out[32, 32], image[32, 32])


def test_never_brightens_and_mean_drops():
    image = make_test_image(64, 64)
    out = apply_vignette(image, strength=0.6)
    assert (out <= image + 1e-12).all()
    assert out.mean() < image.mean()


def test_higher_falloff_keeps_midtones_brighter():
    flat = np.ones((65, 65, 3))
    gentle = apply_vignette(flat, strength=0.6, falloff=1.0)
    steep = apply_vignette(flat, strength=0.6, falloff=4.0)
    # Same corners, but the steep falloff leaves the middle brighter.
    assert gentle[0, 0, 0] == pytest.approx(steep[0, 0, 0])
    assert steep.mean() > gentle.mean()


def test_shape_dtype_and_uint8():
    image = (make_test_image(32, 32) * 255).astype(np.uint8)
    out = apply_vignette(image)
    assert out.dtype == np.uint8 and out.shape == image.shape
    float_out = apply_vignette(make_test_image(32, 32))
    assert float_out.dtype == np.float64
    assert float_out.min() >= 0.0 and float_out.max() <= 1.0


def test_single_pixel_image():
    image = np.array([[[0.5, 0.25, 0.75]]])
    assert np.allclose(apply_vignette(image, strength=1.0), image)


def test_input_not_mutated_and_deterministic():
    image = make_test_image(32, 32)
    copy = image.copy()
    first = apply_vignette(image)
    assert (image == copy).all()
    assert (first == apply_vignette(image)).all()


def test_invalid_parameters_rejected():
    image = make_test_image(16, 16)
    for bad in (-0.1, 1.1, np.nan, "strong"):
        with pytest.raises(ValueError):
            apply_vignette(image, strength=bad)
    for bad in (0.0, -1.0, np.inf, "steep"):
        with pytest.raises(ValueError):
            apply_vignette(image, falloff=bad)
    with pytest.raises(ValueError):
        vignette_mask(0, 10)
    with pytest.raises(ValueError):
        vignette_mask(10, -3)


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_vignette(np.zeros((16, 16)))            # 2D
    with pytest.raises(ValueError):
        apply_vignette(np.zeros((16, 16, 1)))         # 1 channel
    with pytest.raises(ValueError):
        apply_vignette(np.empty((0, 4, 3)))           # empty
    with pytest.raises(ValueError):
        apply_vignette(np.full((8, 8, 3), np.inf))    # non-finite
    with pytest.raises(ValueError):
        apply_vignette(np.full((8, 8, 3), 2.0))       # out of range
    with pytest.raises(ValueError):
        apply_vignette(np.zeros((8, 8, 3), dtype=np.int32))
