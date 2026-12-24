"""Tests for tilt_shift_filter (focus band, growing blur, validation)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from tilt_shift_filter.tilt_shift_filter import (
    blur_mask,
    box_blur,
    gaussian_blur,
    tilt_shift,
)


def checker(height=120, width=80):
    yy, xx = np.mgrid[0:height, 0:width]
    return (((yy // 4) + (xx // 4)) % 2).astype(float)


def edge_strength(img, row):
    return float(np.abs(np.diff(img[row], axis=0)).mean())


def test_shape_range_and_input_untouched():
    rng = np.random.default_rng(3)
    image = rng.random((40, 50, 3))
    original = image.copy()
    out = tilt_shift(image)
    assert out.shape == image.shape
    assert 0.0 <= out.min() and out.max() <= 1.0
    assert np.array_equal(image, original)
    grey = tilt_shift(rng.random((30, 30)))
    assert grey.shape == (30, 30)


def test_focus_band_pixel_identical():
    image = checker()
    out = tilt_shift(image, focus_center=0.5, focus_width=0.2,
                     feather=0.3, max_sigma=5.0)
    # Band spans row fractions 0.4-0.6, i.e. roughly rows 48-71.
    assert np.array_equal(out[52:68], image[52:68])


def test_far_rows_are_blurred():
    image = checker()
    out = tilt_shift(image, focus_center=0.5, focus_width=0.2,
                     feather=0.3, max_sigma=5.0)
    assert edge_strength(out, 3) < 0.3 * edge_strength(image, 3)
    assert edge_strength(out, 116) < 0.3 * edge_strength(image, 116)
    assert not np.allclose(out[3], image[3])


def test_blur_grows_with_distance_from_band():
    image = checker()
    out = tilt_shift(image, focus_center=0.5, focus_width=0.2,
                     feather=0.3, max_sigma=5.0)
    in_band = edge_strength(out, 60)
    in_feather = edge_strength(out, 35)
    far = edge_strength(out, 5)
    assert in_band > in_feather > far


def test_blur_mask_values_and_symmetry():
    mask = blur_mask(101, focus_center=0.5, focus_width=0.2, feather=0.25)
    assert mask[50] == 0.0
    assert mask[0] == 1.0 and mask[-1] == 1.0
    # Row 25: distance 0.25 - 0.1 = 0.15, t = 0.6, smoothstep = 0.648.
    assert mask[25] == pytest.approx(0.648)
    assert np.allclose(mask, mask[::-1])
    assert np.all((0.0 <= mask) & (mask <= 1.0))


def test_gaussian_blur_constant_and_impulse():
    constant = np.full((20, 20), 0.4)
    assert np.allclose(gaussian_blur(constant, 3.0), 0.4)
    impulse = np.zeros((31, 31))
    impulse[15, 15] = 1.0
    blurred = gaussian_blur(impulse, 2.0)
    assert blurred.max() < 1.0
    assert blurred[15, 15] == blurred.max()
    assert blurred.sum() == pytest.approx(1.0, abs=0.01)  # mass kept
    copy = gaussian_blur(impulse, 0.0)
    assert np.array_equal(copy, impulse) and copy is not impulse


def test_box_blur_known_values():
    impulse = np.zeros((3, 3))
    impulse[1, 1] = 1.0
    assert np.allclose(box_blur(impulse, 1), 1.0 / 9.0)
    assert np.array_equal(box_blur(impulse, 0), impulse)
    assert np.allclose(box_blur(np.full((9, 9), 0.7), 4), 0.7)


def test_zero_max_sigma_returns_copy():
    image = checker(30, 30)
    out = tilt_shift(image, max_sigma=0.0)
    assert np.array_equal(out, image) and out is not image


def test_focus_band_can_sit_at_top():
    image = checker()
    out = tilt_shift(image, focus_center=0.0, focus_width=0.2,
                     feather=0.3, max_sigma=5.0)
    assert np.array_equal(out[:8], image[:8])
    assert edge_strength(out, 116) < 0.3 * edge_strength(image, 116)


def test_saturation_boost_and_grey_noop():
    colour = np.tile(np.array([0.8, 0.2, 0.2]), (10, 10, 1))
    boosted = tilt_shift(colour, saturation=2.0)
    spread_before = colour[0, 0].max() - colour[0, 0].min()
    spread_after = boosted[0, 0].max() - boosted[0, 0].min()
    assert spread_after > spread_before
    grey = np.full((10, 10), 0.5)
    assert np.allclose(tilt_shift(grey, saturation=2.0), 0.5)
    desaturated = tilt_shift(colour, saturation=0.0)
    assert np.allclose(desaturated[0, 0],
                       desaturated[0, 0, 0])  # all channels equal


def test_wider_band_changes_less():
    image = checker()
    narrow = tilt_shift(image, focus_width=0.05, max_sigma=5.0)
    wide = tilt_shift(image, focus_width=0.6, max_sigma=5.0)
    assert np.abs(wide - image).mean() < np.abs(narrow - image).mean()


def test_single_and_alpha_channels():
    rng = np.random.default_rng(1)
    one = tilt_shift(rng.random((20, 20, 1)))
    assert one.shape == (20, 20, 1)
    rgba = np.dstack([checker(40, 40)] * 3 + [np.ones((40, 40))])
    out = tilt_shift(rgba, max_sigma=3.0)
    assert out.shape == rgba.shape
    assert np.allclose(out[..., 3], 1.0)  # uniform alpha stays uniform


def test_invalid_images_rejected():
    for bad in (np.zeros(10), np.zeros((4, 4, 2)), np.zeros((0, 4)),
                np.full((4, 4), 1.5), np.full((4, 4), -0.1),
                np.full((4, 4), np.nan), np.full((4, 4), np.inf),
                "not an image", None):
        with pytest.raises(ValueError):
            tilt_shift(bad)


def test_invalid_parameters_rejected():
    image = checker(20, 20)
    for kwargs in ({"focus_center": -0.1}, {"focus_center": 1.1},
                   {"focus_width": -0.5}, {"focus_width": 2},
                   {"feather": 0}, {"feather": -0.2}, {"feather": 1.5},
                   {"max_sigma": -1}, {"max_sigma": 100},
                   {"saturation": -1}, {"saturation": 4},
                   {"focus_center": True}, {"max_sigma": "big"}):
        with pytest.raises(ValueError):
            tilt_shift(image, **kwargs)


def test_blur_helpers_validation():
    image = checker(20, 20)
    for bad_height in (0, -3, 2.5, True, "10"):
        with pytest.raises(ValueError):
            blur_mask(bad_height)
    with pytest.raises(ValueError):
        blur_mask(10, feather=0)
    for bad_sigma in (-1, "x", True, np.inf):
        with pytest.raises(ValueError):
            gaussian_blur(image, bad_sigma)
    for bad_radius in (-1, 1.5, True, "2"):
        with pytest.raises(ValueError):
            box_blur(image, bad_radius)
    assert blur_mask(1).shape == (1,)
