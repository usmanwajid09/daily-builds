"""Tests for glass_block_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from glass_block_filter.glass_block_filter import (
    apply_glass_block,
    displacement_map,
    make_test_image,
)


def test_identity_when_no_displacement_and_no_frost():
    image = make_test_image(32, 40)
    out = apply_glass_block(image, max_displacement=0, frost=0.0)
    assert np.allclose(out, image)


def test_flat_image_unchanged():
    flat = np.full((32, 32, 3), (0.2, 0.5, 0.8))
    assert np.allclose(apply_glass_block(flat, seed=3), flat)
    gray = np.full((24, 24), 0.4)
    assert np.allclose(apply_glass_block(gray, seed=3), gray)


def test_deterministic_with_seed():
    image = make_test_image(48, 48)
    first = apply_glass_block(image, seed=7)
    assert np.array_equal(first, apply_glass_block(image, seed=7))
    assert not np.array_equal(first, apply_glass_block(image, seed=8))


def test_displacement_map_bounds_and_block_constancy():
    dy, dx = displacement_map((40, 40), block_size=8, max_displacement=4,
                              seed=0)
    assert dy.shape == dx.shape == (40, 40)
    assert np.abs(dy).max() <= 4 and np.abs(dx).max() <= 4
    # Constant inside each 8x8 block.
    assert (dy[:8, :8] == dy[0, 0]).all()
    assert (dx[8:16, 16:24] == dx[8, 16]).all()
    # Different blocks (almost surely) get different offsets.
    blocks = {(dy[i, j], dx[i, j]) for i in range(0, 40, 8)
              for j in range(0, 40, 8)}
    assert len(blocks) > 5


def test_zero_displacement_map_is_zero():
    dy, dx = displacement_map((20, 30), max_displacement=0, seed=5)
    assert (dy == 0).all() and (dx == 0).all()


def test_shape_and_range_preserved_rgb_and_gray():
    image = make_test_image(37, 50)  # not a multiple of block_size
    out = apply_glass_block(image, block_size=8)
    assert out.shape == image.shape
    assert out.min() >= 0.0 and out.max() <= 1.0
    gray = image[:, :, 0]
    assert apply_glass_block(gray).shape == gray.shape


def test_frost_one_gives_flat_blocks():
    image = make_test_image(32, 32)
    out = apply_glass_block(image, block_size=8, frost=1.0, seed=1)
    block = out[:8, :8]
    assert np.allclose(block, block[0, 0])  # one colour per block
    assert len(np.unique(out.reshape(-1, 3), axis=0)) <= 16


def test_more_frost_reduces_std():
    image = make_test_image(64, 64)
    sharp = apply_glass_block(image, frost=0.0, seed=2)
    frosted = apply_glass_block(image, frost=0.8, seed=2)
    assert frosted.std() < sharp.std()


def test_mean_roughly_preserved():
    image = make_test_image(64, 64)
    out = apply_glass_block(image, seed=0)
    assert out.mean() == pytest.approx(image.mean(), abs=0.05)


def test_effect_actually_changes_image():
    image = make_test_image(64, 64)
    out = apply_glass_block(image, seed=0)
    assert np.abs(out - image).mean() > 0.01


def test_uint8_input_gives_uint8_output():
    image = (make_test_image(32, 32) * 255).astype(np.uint8)
    out = apply_glass_block(image)
    assert out.dtype == np.uint8 and out.shape == image.shape
    flat = np.full((16, 16), 128, dtype=np.uint8)
    assert (apply_glass_block(flat) == 128).all()


def test_input_not_mutated():
    image = make_test_image(24, 24)
    copy = image.copy()
    apply_glass_block(image)
    assert (image == copy).all()


def test_make_test_image_properties():
    image = make_test_image(24, 40)
    assert image.shape == (24, 40, 3)
    assert image.min() >= 0.0 and image.max() <= 1.0
    assert (image == make_test_image(24, 40)).all()
    with pytest.raises(ValueError):
        make_test_image(2, 64)


def test_invalid_parameters_rejected():
    image = make_test_image(16, 16)
    for kwargs in ({"block_size": 0}, {"block_size": 129},
                   {"block_size": 2.5}, {"block_size": True},
                   {"max_displacement": -1}, {"max_displacement": 65},
                   {"seed": -1}, {"seed": 1.5}, {"seed": "0"},
                   {"frost": -0.1}, {"frost": 1.1}, {"frost": np.nan}):
        with pytest.raises(ValueError):
            apply_glass_block(image, **kwargs)
    with pytest.raises(ValueError):
        displacement_map((0, 10))


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_glass_block(np.zeros((16, 16, 4)))
    with pytest.raises(ValueError):
        apply_glass_block(np.zeros((16,)))
    with pytest.raises(ValueError):
        apply_glass_block(np.empty((0, 4)))
    with pytest.raises(ValueError):
        apply_glass_block(np.full((8, 8), np.nan))
    with pytest.raises(ValueError):
        apply_glass_block(np.full((8, 8, 3), 2.0))
    with pytest.raises(ValueError):
        apply_glass_block(np.zeros((8, 8), dtype=np.int32))
