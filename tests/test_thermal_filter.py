"""Tests for thermal_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from thermal_filter.thermal_filter import (
    PALETTES,
    apply_thermal,
    make_test_image,
    mean_temperature,
    palette_lut,
    temperature_map,
    to_grayscale,
)


def test_output_shape_and_range():
    out = apply_thermal(make_test_image(50, 37))
    assert out.shape == (50, 37, 3)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_black_is_cold_and_white_is_white_hot():
    for palette in PALETTES:
        assert np.allclose(apply_thermal(np.zeros((8, 8)),
                                         palette=palette), 0.0)
        assert np.allclose(apply_thermal(np.ones((8, 8)),
                                         palette=palette), 1.0)


def test_iron_ramp_goes_purple_red_orange_yellow():
    lut = palette_lut("iron", size=257)  # stops land on exact rows
    assert lut[0] == pytest.approx([0.0, 0.0, 0.0])
    assert lut[64] == pytest.approx([0.35, 0.0, 0.55])    # purple @ 0.25
    assert lut[128] == pytest.approx([0.85, 0.05, 0.05])  # red @ 0.50
    orange = lut[int(0.70 * 256)]
    assert orange[0] > 0.95 and 0.4 < orange[1] < 0.6 and orange[2] < 0.05
    yellow = lut[int(0.87 * 256)]
    assert yellow[0] > 0.95 and yellow[1] > 0.8 and yellow[2] < 0.2
    assert lut[-1] == pytest.approx([1.0, 1.0, 1.0])


def test_rainbow_ramp_goes_blue_cyan_green_yellow_red():
    lut = palette_lut("rainbow", size=1001)
    blue, cyan, green = lut[200], lut[400], lut[600]
    assert blue[2] > blue[0] and blue[2] > blue[1]
    assert cyan[1] > 0.8 and cyan[2] > 0.8 and cyan[0] < 0.1
    assert green[1] > green[0] and green[1] > green[2]
    assert lut[780][0] > 0.9 and lut[780][1] > 0.8   # yellow
    assert lut[920][0] > lut[920][1]                  # red


def test_iron_lut_brightness_increases_with_temperature():
    # Ironbow is luminance-ordered (rainbow is not: yellow outshines red).
    weights = np.array([0.299, 0.587, 0.114])
    brightness = palette_lut("iron", size=512) @ weights
    assert np.all(np.diff(brightness) >= -1e-9)
    assert brightness[0] == pytest.approx(0.0)
    assert brightness[-1] == pytest.approx(1.0)
    for palette in PALETTES:
        lut = palette_lut(palette, size=64)
        assert lut[0] == pytest.approx([0.0, 0.0, 0.0])
        assert lut[-1] == pytest.approx([1.0, 1.0, 1.0])


def test_mid_gray_is_reddish_in_iron():
    out = apply_thermal(np.full((8, 8), 0.5), palette="iron")
    red, green, blue = out[0, 0]
    assert red > 0.8 and red > green and red > blue


def test_hotter_pixels_render_brighter():
    ramp = np.tile(np.linspace(0.0, 1.0, 32), (4, 1))
    out = apply_thermal(ramp)
    brightness = out[0] @ np.array([0.299, 0.587, 0.114])
    assert np.all(np.diff(brightness) >= -1e-9)
    assert brightness[-1] > brightness[0] + 0.9


def test_gamma_reshapes_temperature():
    gray = np.full((8, 8), 0.5)
    assert temperature_map(gray, gamma=1.0) == pytest.approx(0.5)
    assert temperature_map(gray, gamma=2.0) == pytest.approx(0.25)
    assert temperature_map(gray, gamma=0.5) == pytest.approx(np.sqrt(0.5))
    # Gamma leaves the extremes alone but moves the rendered colour.
    assert np.allclose(apply_thermal(np.ones((4, 4)), gamma=2.0), 1.0)
    cold = apply_thermal(gray, gamma=2.0)[0, 0]
    hot = apply_thermal(gray, gamma=0.5)[0, 0]
    assert hot.mean() > cold.mean()
    assert mean_temperature(gray, gamma=2.0) < \
        mean_temperature(gray, gamma=0.5)


def test_custom_palettes():
    plain = [(0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 1.0)]
    lut = palette_lut(plain, size=3)
    assert lut[1] == pytest.approx([0.0, 1.0, 0.0])
    stopped = [(0.0, (0.0, 0.0, 0.0)), (0.25, (1.0, 0.0, 0.0)),
               (1.0, (1.0, 1.0, 1.0))]
    lut = palette_lut(stopped, size=5)
    assert lut[1] == pytest.approx([1.0, 0.0, 0.0])  # stop at 0.25
    out = apply_thermal(np.full((4, 4), 0.25), palette=stopped)
    assert out[0, 0][0] > 0.95 and out[0, 0][1] < 0.05


def test_grayscale_matches_rgb_grey():
    gray = np.tile(np.linspace(0.05, 0.95, 32), (32, 1))
    rgb = np.stack([gray] * 3, axis=2)
    assert np.allclose(apply_thermal(gray), apply_thermal(rgb))
    # Luminance drives it: pure green reads hotter than pure blue.
    green = apply_thermal(np.tile([0.0, 1.0, 0.0], (4, 4, 1)))
    blue = apply_thermal(np.tile([0.0, 0.0, 1.0], (4, 4, 1)))
    assert mean_temperature(np.tile([0.0, 1.0, 0.0], (4, 4, 1))) > \
        mean_temperature(np.tile([0.0, 0.0, 1.0], (4, 4, 1)))
    assert green.mean() > blue.mean()


def test_uint8_input_gives_uint8_output():
    image = (make_test_image(32, 32) * 255).astype(np.uint8)
    out = apply_thermal(image)
    assert out.dtype == np.uint8
    assert out.shape == (32, 32, 3)
    assert (apply_thermal(np.zeros((4, 4), dtype=np.uint8)) == 0).all()
    assert (apply_thermal(np.full((4, 4), 255, dtype=np.uint8)) == 255).all()


def test_input_not_mutated_and_deterministic():
    image = make_test_image(24, 24)
    copy = image.copy()
    first = apply_thermal(image)
    assert (image == copy).all()
    assert (first == apply_thermal(image)).all()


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
    for bad in (0.0, 0.05, 5.5, -1.0, np.nan, "2", True, None):
        with pytest.raises(ValueError):
            apply_thermal(image, gamma=bad)
    for bad in ("jet", "", 42, None, [(0.0, 0.0, 0.0)],
                [(0.0, 0.0), (1.0, 1.0)],
                [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
                [(0.1, (0.0, 0.0, 0.0)), (1.0, (1.0, 1.0, 1.0))],
                [(0.0, (0.0, 0.0, 0.0)), (0.5, (1.0, 0.0, 0.0)),
                 (0.5, (1.0, 1.0, 1.0)), (1.0, (1.0, 1.0, 1.0))],
                [(0.0, 0.0, 0.0), (1.0, (1.0, 1.0, 1.0))]):
        with pytest.raises(ValueError):
            apply_thermal(image, palette=bad)
    for bad in (0, 1, 5000, 2.5, "256", True):
        with pytest.raises(ValueError):
            palette_lut("iron", size=bad)


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_thermal(np.zeros((16, 16, 4)))
    with pytest.raises(ValueError):
        apply_thermal(np.zeros((16,)))
    with pytest.raises(ValueError):
        apply_thermal(np.empty((0, 4)))
    with pytest.raises(ValueError):
        apply_thermal(np.full((8, 8), np.nan))
    with pytest.raises(ValueError):
        apply_thermal(np.full((8, 8, 3), 1.5))
    with pytest.raises(ValueError):
        apply_thermal(np.zeros((8, 8), dtype=np.int32))
