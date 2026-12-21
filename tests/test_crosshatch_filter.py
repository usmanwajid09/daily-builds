"""Tests for crosshatch_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from crosshatch_filter.crosshatch_filter import (
    apply_crosshatch,
    hatch_masks,
    ink_coverage,
    make_test_image,
    to_grayscale,
)


def test_flat_white_stays_white():
    out = apply_crosshatch(np.ones((32, 32)))
    assert np.allclose(out, 1.0)
    assert ink_coverage(out) == 0.0


def test_near_white_below_first_threshold_stays_white():
    # darkness 0.1 < 0.2, so no hatch family switches on.
    assert np.allclose(apply_crosshatch(np.full((32, 32), 0.9)), 1.0)


def test_darker_flat_tones_get_more_ink():
    coverages = [ink_coverage(apply_crosshatch(np.full((48, 48), tone)))
                 for tone in (0.9, 0.7, 0.5, 0.3, 0.1)]
    assert coverages == sorted(coverages)
    assert coverages[0] == 0.0
    assert coverages[-1] > 0.4  # all four directions inked


def test_each_threshold_adds_a_direction():
    # Tones just past each threshold gain strictly more ink than the last.
    tones = (0.79, 0.59, 0.39, 0.19)  # darkness 0.21, 0.41, 0.61, 0.81
    coverages = [ink_coverage(apply_crosshatch(np.full((60, 60), t)))
                 for t in tones]
    assert all(b > a for a, b in zip(coverages, coverages[1:]))


def test_output_is_binary_ink_on_paper():
    out = apply_crosshatch(make_test_image(48, 48))
    assert set(np.unique(out)) <= {0.0, 1.0}
    custom = apply_crosshatch(make_test_image(48, 48), ink=0.2, paper=0.95)
    assert set(np.unique(custom)) <= {0.2, 0.95}


def test_rgb_input_gives_hxw_output_in_range():
    image = make_test_image(32, 40)
    out = apply_crosshatch(image)
    assert out.shape == (32, 40)
    assert out.dtype == np.float64
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_grayscale_matches_rgb_grey():
    gray = np.tile(np.linspace(0.05, 0.95, 32), (32, 1))
    rgb = np.stack([gray] * 3, axis=2)
    assert np.allclose(apply_crosshatch(gray), apply_crosshatch(rgb))


def test_smaller_spacing_means_more_ink():
    image = np.full((60, 60), 0.1)
    dense = ink_coverage(apply_crosshatch(image, spacing=3))
    sparse = ink_coverage(apply_crosshatch(image, spacing=12))
    assert dense > sparse


def test_wider_lines_mean_more_ink():
    image = np.full((60, 60), 0.5)
    thin = ink_coverage(apply_crosshatch(image, spacing=6, line_width=1))
    thick = ink_coverage(apply_crosshatch(image, spacing=6, line_width=3))
    assert thick > thin


def test_hatch_masks_cover_expected_share():
    masks = hatch_masks((60, 60), spacing=6, line_width=1)
    assert len(masks) == 4
    for mask in masks:
        assert mask.shape == (60, 60) and mask.dtype == bool
        assert mask.mean() == pytest.approx(1 / 6, abs=0.02)


def test_custom_thresholds_shift_onset():
    tone = np.full((48, 48), 0.7)  # darkness 0.3
    assert ink_coverage(apply_crosshatch(tone)) > 0.0
    strict = apply_crosshatch(tone, thresholds=(0.5, 0.6, 0.7, 0.8))
    assert np.allclose(strict, 1.0)


def test_uint8_input_gives_uint8_output():
    out = apply_crosshatch(np.full((24, 24), 30, dtype=np.uint8))
    assert out.dtype == np.uint8 and out.shape == (24, 24)
    assert set(np.unique(out)) <= {0, 255}
    white = apply_crosshatch(np.full((24, 24), 255, dtype=np.uint8))
    assert (white == 255).all()


def test_input_not_mutated_and_deterministic():
    image = make_test_image(24, 24)
    copy = image.copy()
    first = apply_crosshatch(image)
    assert (image == copy).all()
    assert (first == apply_crosshatch(image)).all()


def test_to_grayscale_and_make_test_image():
    image = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    assert to_grayscale(image)[0] == pytest.approx([0.299, 0.587, 0.114])
    test = make_test_image(24, 40)
    assert test.shape == (24, 40, 3)
    assert test.min() >= 0.0 and test.max() <= 1.0
    with pytest.raises(ValueError):
        make_test_image(2, 64)


def test_invalid_parameters_rejected():
    image = make_test_image(16, 16)
    for kwargs in ({"spacing": 1}, {"spacing": 65}, {"spacing": 2.5},
                   {"spacing": True}, {"line_width": 0},
                   {"line_width": 6},  # must be < spacing
                   {"ink": -0.1}, {"paper": 1.1}, {"ink": 0.9, "paper": 0.5},
                   {"thresholds": (0.2, 0.4, 0.6)},
                   {"thresholds": (0.4, 0.2, 0.6, 0.8)},
                   {"thresholds": (0.2, 0.4, 0.6, 1.2)},
                   {"thresholds": "dark"}):
        with pytest.raises(ValueError):
            apply_crosshatch(image, **kwargs)


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_crosshatch(np.zeros((16, 16, 4)))
    with pytest.raises(ValueError):
        apply_crosshatch(np.zeros((16,)))
    with pytest.raises(ValueError):
        apply_crosshatch(np.empty((0, 4)))
    with pytest.raises(ValueError):
        apply_crosshatch(np.full((8, 8), np.nan))
    with pytest.raises(ValueError):
        apply_crosshatch(np.full((8, 8, 3), 2.0))
    with pytest.raises(ValueError):
        apply_crosshatch(np.zeros((8, 8), dtype=np.int32))
    with pytest.raises(ValueError):
        ink_coverage(np.zeros((8, 8, 3)))
