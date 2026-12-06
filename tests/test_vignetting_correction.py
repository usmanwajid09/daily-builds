"""Tests for vignetting_correction."""

import numpy as np
import pytest

from vignetting_correction import (
    apply_vignette,
    correct_vignetting,
    detect_vignetting,
    estimate_vignette,
)


def make_flat(height=96, width=128, value=180.0, seed=0):
    rng = np.random.default_rng(seed)
    image = np.full((height, width), value)
    image[20:40, 30:60] = 90.0
    image[60:80, 80:110] = 120.0
    return np.clip(image + rng.normal(0.0, 3.0, size=image.shape), 0, 255)


def test_detect_flags_strong_vignette():
    image = apply_vignette(make_flat(), strength=0.5)
    has_vignette, ratio = detect_vignetting(image)
    assert has_vignette is True
    assert ratio < 0.85


def test_detect_no_vignette_on_flat_image():
    has_vignette, ratio = detect_vignetting(make_flat())
    assert has_vignette is False
    assert ratio > 0.9


def test_correction_improves_corner_centre_ratio():
    image = apply_vignette(make_flat(), strength=0.5)
    _, ratio_before = detect_vignetting(image)
    corrected = correct_vignetting(image)
    _, ratio_after = detect_vignetting(corrected)
    assert ratio_after > ratio_before
    assert ratio_after > 0.9


def test_corrected_shape_and_dtype_preserved():
    image = apply_vignette(make_flat(), strength=0.5).astype(np.uint8)
    corrected = correct_vignetting(image)
    assert corrected.shape == image.shape
    assert corrected.dtype == image.dtype
    assert corrected.min() >= 0 and corrected.max() <= 255


def test_gain_map_corners_above_one_centre_near_one():
    image = apply_vignette(make_flat(), strength=0.5)
    gain = estimate_vignette(image)
    assert gain.shape == image.shape
    h, w = gain.shape
    assert gain[0, 0] > 1.0
    assert gain[h // 2, w // 2] == pytest.approx(1.0, abs=0.05)
    assert gain.max() <= 3.0
    assert (gain >= 1.0).all()


def test_correction_of_flat_image_nearly_unchanged():
    image = make_flat()
    corrected = correct_vignetting(image)
    assert np.allclose(corrected, image, atol=6.0)
    assert np.abs(corrected - image).mean() < 2.0


def test_apply_vignette_darkens_corners():
    image = make_flat()
    vignetted = apply_vignette(image, strength=0.5)
    h, w = image.shape
    assert vignetted[0, 0] < image[0, 0]
    assert vignetted[h // 2, w // 2] == pytest.approx(image[h // 2, w // 2], abs=5.0)
    assert vignetted.shape == image.shape


def test_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError):
        detect_vignetting(np.zeros(10))  # 1D
    with pytest.raises(ValueError):
        detect_vignetting(np.zeros((0, 10)))  # empty
    with pytest.raises(ValueError):
        apply_vignette(make_flat(), strength=-0.1)  # negative strength
    with pytest.raises(ValueError):
        apply_vignette(make_flat(), strength=1.5)  # strength > 1
    with pytest.raises(ValueError):
        correct_vignetting(np.full((10, 10), np.nan))  # non-finite


def test_colour_image_works():
    gray = make_flat()
    colour = np.stack([gray, gray * 0.9, gray * 0.8], axis=2)
    vignetted = apply_vignette(colour, strength=0.5)
    assert vignetted.shape == colour.shape
    has_vignette, ratio = detect_vignetting(vignetted)
    assert has_vignette is True
    assert ratio < 0.85
    corrected = correct_vignetting(vignetted)
    assert corrected.shape == colour.shape
    _, ratio_after = detect_vignetting(corrected)
    assert ratio_after > ratio
    gain = estimate_vignette(vignetted)
    assert gain.shape == gray.shape
