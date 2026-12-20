"""Tests for duotone_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from duotone_filter.duotone_filter import (
    apply_duotone,
    duotone_palette,
    luminance,
    make_test_image,
)

SHADOW = (0.1, 0.2, 0.4)
HIGHLIGHT = (0.9, 0.7, 0.3)


def test_black_maps_to_shadow_white_to_highlight():
    image = np.array([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]])
    out = apply_duotone(image, SHADOW, HIGHLIGHT)
    assert out[0, 0] == pytest.approx(SHADOW)
    assert out[0, 1] == pytest.approx(HIGHLIGHT)


def test_mid_grey_maps_to_midpoint():
    image = np.full((4, 4, 3), 0.5)
    out = apply_duotone(image, SHADOW, HIGHLIGHT)
    midpoint = [(s + h) / 2 for s, h in zip(SHADOW, HIGHLIGHT)]
    assert out[0, 0] == pytest.approx(midpoint)
    assert np.allclose(out, out[0, 0])  # uniform in, uniform out


def test_luminance_of_primaries():
    image = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    assert luminance(image)[0] == pytest.approx([0.299, 0.587, 0.114])
    assert luminance(np.ones((3, 3, 3))).max() == pytest.approx(1.0)


def test_black_to_white_is_grayscale_luminance():
    image = make_test_image(32, 32)
    out = apply_duotone(image, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    lum = luminance(image)
    for channel in range(3):
        assert np.allclose(out[..., channel], lum)


def test_output_lies_on_endpoint_line():
    image = make_test_image(32, 32)
    out = apply_duotone(image, SHADOW, HIGHLIGHT)
    shadow, highlight = np.array(SHADOW), np.array(HIGHLIGHT)
    direction = highlight - shadow
    # Recover t per pixel from the red channel and rebuild the colour.
    t = (out[..., 0] - shadow[0]) / direction[0]
    rebuilt = shadow + t[..., None] * direction
    assert np.allclose(out, rebuilt)
    assert t.min() >= 0.0 and t.max() <= 1.0


def test_same_luminance_same_output_colour():
    # Pure green (lum 0.587) vs grey 0.587: colour is discarded.
    image = np.array([[[0.0, 1.0, 0.0], [0.587, 0.587, 0.587]]])
    out = apply_duotone(image, SHADOW, HIGHLIGHT)
    assert out[0, 0] == pytest.approx(out[0, 1])


def test_gamma_darkens_or_brightens_midtones():
    image = np.full((4, 4, 3), 0.5)
    plain = apply_duotone(image, (0, 0, 0), (1, 1, 1), gamma=1.0)[0, 0, 0]
    dark = apply_duotone(image, (0, 0, 0), (1, 1, 1), gamma=2.0)[0, 0, 0]
    bright = apply_duotone(image, (0, 0, 0), (1, 1, 1), gamma=0.5)[0, 0, 0]
    assert plain == pytest.approx(0.5)
    assert dark == pytest.approx(0.25)
    assert bright == pytest.approx(np.sqrt(0.5))


def test_palette_endpoints_and_monotonic_steps():
    palette = duotone_palette(5, SHADOW, HIGHLIGHT)
    assert palette.shape == (5, 3)
    assert palette[0] == pytest.approx(SHADOW)
    assert palette[-1] == pytest.approx(HIGHLIGHT)
    assert palette[2] == pytest.approx([(s + h) / 2
                                        for s, h in zip(SHADOW, HIGHLIGHT)])
    with pytest.raises(ValueError):
        duotone_palette(1)


def test_shape_dtype_and_uint8():
    image = (make_test_image(32, 32) * 255).astype(np.uint8)
    out = apply_duotone(image, SHADOW, HIGHLIGHT)
    assert out.dtype == np.uint8 and out.shape == image.shape
    extremes = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)
    mapped = apply_duotone(extremes, (0, 0, 0), (1, 1, 1))
    assert mapped[0].tolist() == [[0, 0, 0], [255, 255, 255]]
    float_out = apply_duotone(make_test_image(32, 32))
    assert float_out.dtype == np.float64
    assert float_out.min() >= 0.0 and float_out.max() <= 1.0


def test_input_not_mutated_and_deterministic():
    image = make_test_image(32, 32)
    copy = image.copy()
    first = apply_duotone(image, SHADOW, HIGHLIGHT)
    assert (image == copy).all()
    assert (first == apply_duotone(image, SHADOW, HIGHLIGHT)).all()


def test_make_test_image_properties():
    image = make_test_image(24, 40)
    assert image.shape == (24, 40, 3)
    assert image.min() >= 0.0 and image.max() <= 1.0
    assert (image == make_test_image(24, 40)).all()
    with pytest.raises(ValueError):
        make_test_image(64, 2)


def test_invalid_colours_rejected():
    image = make_test_image(16, 16)
    for bad in ((0.1, 0.2), (0.1, 0.2, 1.5), (0.1, np.nan, 0.3),
                "red", (0.1, 0.2, 0.3, 0.4)):
        with pytest.raises(ValueError):
            apply_duotone(image, shadow=bad)
        with pytest.raises(ValueError):
            apply_duotone(image, highlight=bad)


def test_invalid_gamma_rejected():
    image = make_test_image(16, 16)
    for bad in (0.0, -1.0, 5.1, np.nan, np.inf, "soft", True):
        with pytest.raises(ValueError):
            apply_duotone(image, gamma=bad)


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_duotone(np.zeros((16, 16)))            # 2D
    with pytest.raises(ValueError):
        apply_duotone(np.zeros((16, 16, 4)))         # 4 channels
    with pytest.raises(ValueError):
        apply_duotone(np.empty((0, 4, 3)))           # empty
    with pytest.raises(ValueError):
        apply_duotone(np.full((8, 8, 3), np.nan))   # non-finite
    with pytest.raises(ValueError):
        apply_duotone(np.full((8, 8, 3), -0.1))      # out of range
    with pytest.raises(ValueError):
        luminance(np.zeros((8, 8, 3), dtype=np.int32))
