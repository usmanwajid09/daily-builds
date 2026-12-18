"""Tests for jarvis_judice_ninke_dither."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from jarvis_judice_ninke_dither.jarvis_judice_ninke_dither import (
    DIVISOR,
    KERNEL,
    block_mean_mse,
    compare_jarvis_judice_ninke,
    jarvis_judice_ninke_dither,
    kernel_weights,
    make_test_image,
    plain_threshold,
)


def test_output_binary_and_shape():
    image = make_test_image(48, 40)
    out = jarvis_judice_ninke_dither(image)
    assert out.shape == image.shape
    assert out.dtype == np.uint8
    assert set(np.unique(out)) <= {0, 1}


def test_constant_black_and_white_exact():
    assert jarvis_judice_ninke_dither(np.zeros((20, 20))).sum() == 0
    assert jarvis_judice_ninke_dither(np.ones((20, 20))).sum() == 20 * 20


def test_constant_mid_gray_about_half_white():
    out = jarvis_judice_ninke_dither(np.full((40, 40), 0.5))
    assert out.mean() == pytest.approx(0.5, abs=0.06)


def test_mean_approximately_preserved():
    image = make_test_image()
    out = jarvis_judice_ninke_dither(image)
    assert abs(out.mean() - image.mean()) < 0.02


def test_block_tone_beats_plain_threshold():
    image = make_test_image()
    out = jarvis_judice_ninke_dither(image)
    assert block_mean_mse(image, out) < block_mean_mse(
        image, plain_threshold(image))


def test_serpentine_also_binary_and_tone_preserving():
    image = make_test_image()
    out = jarvis_judice_ninke_dither(image, serpentine=True)
    assert set(np.unique(out)) <= {0, 1}
    assert abs(out.mean() - image.mean()) < 0.02


def test_compare_stats_keys_and_means():
    image = make_test_image()
    stats = compare_jarvis_judice_ninke(image)
    assert stats["input_mean"] == pytest.approx(image.mean())
    assert abs(stats["output_mean"] - stats["input_mean"]) < 0.02
    assert stats["output_block_mse"] < stats["threshold_block_mse"]


def test_input_not_mutated_and_deterministic():
    image = make_test_image(32, 32)
    copy = image.copy()
    first = jarvis_judice_ninke_dither(image)
    assert (image == copy).all()
    assert (first == jarvis_judice_ninke_dither(image)).all()


def test_kernel_taps_point_forward():
    # Every tap must land on a not-yet-processed pixel in raster scan.
    for dy, dx, weight in KERNEL:
        assert weight > 0
        assert dy > 0 or (dy == 0 and dx > 0)


def test_invalid_serpentine_rejected():
    with pytest.raises(ValueError):
        jarvis_judice_ninke_dither(make_test_image(16, 16), serpentine="yes")


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        jarvis_judice_ninke_dither(np.zeros(16))
    with pytest.raises(ValueError):
        jarvis_judice_ninke_dither(np.zeros((4, 4, 3)))
    with pytest.raises(ValueError):
        jarvis_judice_ninke_dither(np.empty((0, 4)))
    with pytest.raises(ValueError):
        jarvis_judice_ninke_dither(np.full((8, 8), np.nan))
    with pytest.raises(ValueError):
        jarvis_judice_ninke_dither(np.full((8, 8), 1.2))
    with pytest.raises(ValueError):
        jarvis_judice_ninke_dither(np.full((8, 8), -0.2))


def test_kernel_sums_to_divisor():
    assert DIVISOR == 48
    assert sum(weight for _, _, weight in KERNEL) == 48
    assert sum(w for _, _, w in kernel_weights()) == pytest.approx(1.0)


def test_kernel_layout_exact():
    expected = {(0, 1): 7, (0, 2): 5,
                (1, -2): 3, (1, -1): 5, (1, 0): 7, (1, 1): 5, (1, 2): 3,
                (2, -2): 1, (2, -1): 3, (2, 0): 5, (2, 1): 3, (2, 2): 1}
    assert {(dy, dx): w for dy, dx, w in KERNEL} == expected


def test_constant_gray_fraction_tracks_level():
    for level in (0.25, 0.75):
        out = jarvis_judice_ninke_dither(np.full((48, 48), level))
        assert out.mean() == pytest.approx(level, abs=0.03)

