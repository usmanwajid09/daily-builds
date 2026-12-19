"""Tests for pixelate_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from pixelate_filter.pixelate_filter import (
    apply_pixelate,
    count_unique_colors,
    make_test_image,
)


def test_known_block_means():
    image = np.zeros((4, 4, 3))
    image[:2, :2] = (1.0, 0.0, 0.0)    # red block
    image[:2, 2:] = (0.0, 1.0, 0.0)    # green block
    image[2:, :2] = (0.0, 0.0, 1.0)    # blue block
    image[2:, 2:] = (1.0, 1.0, 1.0)    # white block
    image[0, 0] = (0.0, 0.0, 0.0)      # one black pixel in the red block
    out = apply_pixelate(image, block_size=2)
    assert out[0, 0] == pytest.approx([0.75, 0.0, 0.0])
    assert out[1, 1] == pytest.approx([0.75, 0.0, 0.0])
    assert out[0, 3] == pytest.approx([0.0, 1.0, 0.0])
    assert out[3, 0] == pytest.approx([0.0, 0.0, 1.0])
    assert out[3, 3] == pytest.approx([1.0, 1.0, 1.0])


def test_block_size_one_is_identity():
    image = make_test_image(32, 24)
    assert np.allclose(apply_pixelate(image, block_size=1), image)


def test_constant_image_unchanged():
    image = np.full((20, 20, 3), 0.3)
    assert np.allclose(apply_pixelate(image, block_size=7), image)


def test_huge_block_collapses_to_global_mean():
    image = make_test_image(32, 32)
    out = apply_pixelate(image, block_size=100)
    expected = image.mean(axis=(0, 1))
    assert np.allclose(out, np.broadcast_to(expected, image.shape))
    assert count_unique_colors(out) == 1


def test_global_mean_preserved_exactly():
    image = make_test_image(50, 37)  # dims not divisible by block size
    for block_size in (3, 8, 16):
        out = apply_pixelate(image, block_size=block_size)
        assert out.mean(axis=(0, 1)) == pytest.approx(
            image.mean(axis=(0, 1)), abs=1e-12)


def test_partial_edge_blocks():
    image = np.zeros((5, 3, 3))
    image[4, :, :] = 1.0  # last row is its own partial block (height 1)
    out = apply_pixelate(image, block_size=2)
    assert out.shape == image.shape
    assert (out[:4] == 0.0).all()
    assert (out[4] == 1.0).all()


def test_unique_colors_bounded_by_block_count():
    image = make_test_image(64, 64)
    out = apply_pixelate(image, block_size=8)
    assert count_unique_colors(out) <= 8 * 8
    assert count_unique_colors(out) < count_unique_colors(image)


def test_blocks_are_flat():
    image = make_test_image(32, 32)
    out = apply_pixelate(image, block_size=8)
    for top in range(0, 32, 8):
        for left in range(0, 32, 8):
            block = out[top:top + 8, left:left + 8]
            assert (block == block[0, 0]).all()


def test_shape_dtype_and_uint8():
    image = (make_test_image(32, 32) * 255).astype(np.uint8)
    out = apply_pixelate(image, block_size=4)
    assert out.dtype == np.uint8 and out.shape == image.shape
    float_out = apply_pixelate(make_test_image(32, 32), block_size=4)
    assert float_out.dtype == np.float64
    assert float_out.min() >= 0.0 and float_out.max() <= 1.0


def test_count_unique_colors_known():
    image = np.zeros((2, 2, 3))
    image[0, 1] = (1.0, 0.0, 0.0)
    image[1, 0] = (1.0, 0.0, 0.0)
    image[1, 1] = (0.0, 0.0, 1.0)
    assert count_unique_colors(image) == 3


def test_input_not_mutated_and_deterministic():
    image = make_test_image(32, 32)
    copy = image.copy()
    first = apply_pixelate(image, block_size=5)
    assert (image == copy).all()
    assert (first == apply_pixelate(image, block_size=5)).all()


def test_invalid_block_size_rejected():
    image = make_test_image(16, 16)
    for bad in (0, -2, 2.5, True, "big"):
        with pytest.raises(ValueError):
            apply_pixelate(image, block_size=bad)


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_pixelate(np.zeros((16, 16)))            # 2D
    with pytest.raises(ValueError):
        apply_pixelate(np.zeros((16, 16, 4)))         # 4 channels
    with pytest.raises(ValueError):
        apply_pixelate(np.empty((4, 0, 3)))           # empty
    with pytest.raises(ValueError):
        apply_pixelate(np.full((8, 8, 3), np.nan))    # non-finite
    with pytest.raises(ValueError):
        apply_pixelate(np.full((8, 8, 3), -0.5))      # out of range
    with pytest.raises(ValueError):
        apply_pixelate(np.zeros((8, 8, 3), dtype=np.int32))
