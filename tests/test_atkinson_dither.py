"""Tests for atkinson_dither."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from atkinson_dither.atkinson_dither import (
    DIVISOR,
    KERNEL,
    block_mean_mse,
    compare_atkinson,
    atkinson_dither,
    kernel_weights,
    make_test_image,
    plain_threshold,
)


def test_output_binary_and_shape():
    image = make_test_image(48, 40)
    out = atkinson_dither(image)
    assert out.shape == image.shape
    assert out.dtype == np.uint8
    assert set(np.unique(out)) <= {0, 1}


def test_constant_black_and_white_exact():
    assert atkinson_dither(np.zeros((20, 20))).sum() == 0
    assert atkinson_dither(np.ones((20, 20))).sum() == 20 * 20


def test_constant_mid_gray_about_half_white():
    out = atkinson_dither(np.full((40, 40), 0.5))
    assert out.mean() == pytest.approx(0.5, abs=0.06)


def test_mean_approximately_preserved():
    image = make_test_image()
    out = atkinson_dither(image)
    assert abs(out.mean() - image.mean()) < 0.05


def test_block_tone_beats_plain_threshold():
    image = make_test_image()
    out = atkinson_dither(image)
    assert block_mean_mse(image, out) < block_mean_mse(
        image, plain_threshold(image))


def test_serpentine_also_binary_and_tone_preserving():
    image = make_test_image()
    out = atkinson_dither(image, serpentine=True)
    assert set(np.unique(out)) <= {0, 1}
    assert abs(out.mean() - image.mean()) < 0.05


def test_compare_stats_keys_and_means():
    image = make_test_image()
    stats = compare_atkinson(image)
    assert stats["input_mean"] == pytest.approx(image.mean())
    assert abs(stats["output_mean"] - stats["input_mean"]) < 0.05
    assert stats["output_block_mse"] < stats["threshold_block_mse"]


def test_input_not_mutated_and_deterministic():
    image = make_test_image(32, 32)
    copy = image.copy()
    first = atkinson_dither(image)
    assert (image == copy).all()
    assert (first == atkinson_dither(image)).all()


def test_kernel_taps_point_forward():
    # Every tap must land on a not-yet-processed pixel in raster scan.
    for dy, dx, weight in KERNEL:
        assert weight > 0
        assert dy > 0 or (dy == 0 and dx > 0)


def test_invalid_serpentine_rejected():
    with pytest.raises(ValueError):
        atkinson_dither(make_test_image(16, 16), serpentine="yes")


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        atkinson_dither(np.zeros(16))
    with pytest.raises(ValueError):
        atkinson_dither(np.zeros((4, 4, 3)))
    with pytest.raises(ValueError):
        atkinson_dither(np.empty((0, 4)))
    with pytest.raises(ValueError):
        atkinson_dither(np.full((8, 8), np.nan))
    with pytest.raises(ValueError):
        atkinson_dither(np.full((8, 8), 1.2))
    with pytest.raises(ValueError):
        atkinson_dither(np.full((8, 8), -0.2))


def test_kernel_diffuses_six_eighths_of_error():
    # Atkinson's signature: 6 taps of 1/8 each, so 2/8 of every error
    # is discarded -- that loss is what boosts contrast.
    assert DIVISOR == 8
    assert len(KERNEL) == 6
    assert all(weight == 1 for _, _, weight in KERNEL)
    assert sum(w for _, _, w in kernel_weights()) == pytest.approx(6 / 8)


def test_kernel_layout_exact():
    assert set(KERNEL) == {(0, 1, 1), (0, 2, 1), (1, -1, 1),
                           (1, 0, 1), (1, 1, 1), (2, 0, 1)}


def test_discarded_error_boosts_contrast():
    # A dark gray loses some of its positive error, so it renders a
    # little darker than the input; a light gray renders brighter.
    dark = atkinson_dither(np.full((48, 48), 0.25))
    light = atkinson_dither(np.full((48, 48), 0.75))
    assert dark.mean() < 0.25
    assert light.mean() > 0.75

