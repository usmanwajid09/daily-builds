"""Tests for emboss_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from emboss_filter.emboss_filter import (
    apply_emboss,
    convolve2d,
    emboss_kernel,
    luminance,
    make_test_image,
)


def test_flat_image_becomes_mid_gray():
    for level in (0.0, 0.3, 1.0):
        out = apply_emboss(np.full((16, 16, 3), level))
        assert np.allclose(out, 0.5)


def test_strength_zero_is_flat_mid_gray():
    out = apply_emboss(make_test_image(32, 32), strength=0.0)
    assert np.allclose(out, 0.5)


def test_output_is_grayscale():
    out = apply_emboss(make_test_image(32, 32))
    assert (out[:, :, 0] == out[:, :, 1]).all()
    assert (out[:, :, 1] == out[:, :, 2]).all()


def test_bar_edges_have_dark_and_bright_sides():
    # A bright bar has two opposite edges: one side responds dark,
    # the other bright, like light raking across a raised stripe.
    bar = np.zeros((32, 32, 3))
    bar[:, 12:20] = 1.0
    out = apply_emboss(bar)[:, :, 0]
    assert out.min() < 0.5 < out.max()
    # Far from the edges (and inside the bar) it is flat: mid-gray.
    assert np.allclose(out[:, :8], 0.5)
    assert np.allclose(out[:, 14:18], 0.5)
    assert np.allclose(out[:, 24:], 0.5)
    # The response is localised at the two boundary columns.
    edge_cols = np.where(np.abs(out[16] - 0.5) > 1e-9)[0]
    assert set(edge_cols.tolist()) <= {11, 12, 19, 20}


def test_stronger_strength_wider_response():
    image = make_test_image(64, 64)
    weak = apply_emboss(image, strength=0.5)
    strong = apply_emboss(image, strength=2.0)
    assert strong.std() > weak.std()


def test_kernel_sums_to_zero_and_is_a_copy():
    kernel = emboss_kernel()
    assert kernel.shape == (3, 3)
    assert kernel.sum() == pytest.approx(0.0)
    kernel[0, 0] = 99.0
    assert emboss_kernel()[0, 0] == -1.0


def test_luminance_weights():
    red = np.zeros((2, 2, 3)); red[:, :, 0] = 1.0
    green = np.zeros((2, 2, 3)); green[:, :, 1] = 1.0
    blue = np.zeros((2, 2, 3)); blue[:, :, 2] = 1.0
    assert luminance(red)[0, 0] == pytest.approx(0.299)
    assert luminance(green)[0, 0] == pytest.approx(0.587)
    assert luminance(blue)[0, 0] == pytest.approx(0.114)
    assert luminance(np.ones((2, 2, 3)))[0, 0] == pytest.approx(1.0)


def test_convolve_identity_and_known_value():
    gray = np.arange(9.0).reshape(3, 3)
    identity = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=float)
    assert np.allclose(convolve2d(gray, identity), gray)
    # All-ones kernel at the centre sums the whole 3x3 = 36.
    assert convolve2d(gray, np.ones((3, 3)))[1, 1] == pytest.approx(36.0)


def test_shape_dtype_and_uint8():
    image = (make_test_image(32, 32) * 255).astype(np.uint8)
    out = apply_emboss(image)
    assert out.dtype == np.uint8 and out.shape == image.shape
    flat_out = apply_emboss(np.full((8, 8, 3), 200, dtype=np.uint8))
    assert (flat_out == 128).all()  # rint(0.5 * 255) = 128
    float_out = apply_emboss(make_test_image(32, 32))
    assert float_out.dtype == np.float64
    assert float_out.min() >= 0.0 and float_out.max() <= 1.0


def test_mean_near_mid_gray_on_test_image():
    out = apply_emboss(make_test_image(64, 64))
    assert abs(out.mean() - 0.5) < 0.1
    assert out.std() > 0.0


def test_input_not_mutated_and_deterministic():
    image = make_test_image(32, 32)
    copy = image.copy()
    first = apply_emboss(image)
    assert (image == copy).all()
    assert (first == apply_emboss(image)).all()


def test_invalid_strength_rejected():
    image = make_test_image(16, 16)
    for bad in (-1.0, np.nan, np.inf, "strong"):
        with pytest.raises(ValueError):
            apply_emboss(image, strength=bad)


def test_invalid_convolve_inputs_rejected():
    with pytest.raises(ValueError):
        convolve2d(np.zeros((4, 4, 3)), np.ones((3, 3)))   # gray not 2D
    with pytest.raises(ValueError):
        convolve2d(np.zeros((4, 4)), np.ones((2, 2)))      # even kernel
    with pytest.raises(ValueError):
        convolve2d(np.full((4, 4), np.nan), np.ones((3, 3)))
    with pytest.raises(ValueError):
        convolve2d(np.zeros((4, 4)), np.full((3, 3), np.inf))


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_emboss(np.zeros((16, 16)))            # 2D
    with pytest.raises(ValueError):
        apply_emboss(np.zeros((16, 16, 4)))         # 4 channels
    with pytest.raises(ValueError):
        apply_emboss(np.empty((0, 4, 3)))           # empty
    with pytest.raises(ValueError):
        apply_emboss(np.full((8, 8, 3), np.nan))    # non-finite
    with pytest.raises(ValueError):
        apply_emboss(np.full((8, 8, 3), 1.5))       # out of range
    with pytest.raises(ValueError):
        apply_emboss(np.zeros((8, 8, 3), dtype=np.int32))
