"""Tests for hdr_tone_mapping (operators, luminance, local, validation)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from hdr_tone_mapping.hdr_tone_mapping import (
    exponential,
    gamma_correct,
    local_reinhard,
    log_average_luminance,
    luminance,
    reinhard,
    tone_map,
)


def test_reinhard_known_values_grey():
    out = reinhard(np.array([[0.0, 1.0, 3.0, 9.0]]))
    assert np.allclose(out, [[0.0, 0.5, 0.75, 0.9]])


def test_exposure_scales_and_brightens():
    image = np.array([[0.25, 1.0, 4.0]])
    assert reinhard(image, exposure=3.0)[0, 1] == pytest.approx(0.75)
    dim = reinhard(image, exposure=0.5)
    bright = reinhard(image, exposure=2.0)
    assert np.all(bright > dim)


def test_output_bounded_for_extreme_hdr():
    rng = np.random.default_rng(5)
    image = np.exp(rng.normal(2.0, 3.0, (30, 40, 3)))  # up to ~e^11
    image[0, 0] = 1e6
    original = image.copy()
    for method in ("reinhard", "exponential", "local"):
        out = tone_map(image, method=method, exposure=1.5, gamma=2.2)
        assert out.shape == image.shape
        assert 0.0 <= out.min() and out.max() <= 1.0
    assert reinhard(np.array([[1e6]]))[0, 0] > 0.999
    assert np.array_equal(image, original)  # input untouched
    assert np.allclose(reinhard(np.zeros((3, 3, 3))), 0.0)  # black stays


def test_white_point_maps_to_one():
    out = reinhard(np.array([[1.0, 4.0, 100.0]]), white_point=4.0)
    assert out[0, 0] == pytest.approx(1.0 * (1 + 1 / 16) / 2)
    assert out[0, 1] == pytest.approx(1.0)
    assert out[0, 2] == pytest.approx(1.0)  # beyond white clips


def test_exponential_known_values():
    out = exponential(np.array([[0.0, 1.0]]))
    assert np.allclose(out, [[0.0, 1.0 - np.exp(-1.0)]])
    assert exponential(np.array([[1.0]]), exposure=2.0)[0, 0] == \
        pytest.approx(1.0 - np.exp(-2.0))


def test_colour_ratios_preserved():
    pixel = np.array([[[2.0, 1.0, 0.5]]])
    out = reinhard(pixel)[0, 0]
    assert out[0] / out[1] == pytest.approx(2.0)
    assert out[1] / out[2] == pytest.approx(2.0)
    assert out.max() < 1.0  # nothing clipped, so ratios are exact


def test_luminance_rec709():
    primaries = np.array([[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0],
                           [1.0, 1.0, 1.0]]])
    assert np.allclose(luminance(primaries),
                       [[0.2126, 0.7152, 0.0722, 1.0]])
    grey = np.array([[0.3, 5.0]])
    lum = luminance(grey)
    assert np.array_equal(lum, grey) and lum is not grey
    assert luminance(np.ones((2, 2, 1))).shape == (2, 2)


def test_log_average_luminance():
    assert log_average_luminance(np.full((4, 4), 2.0)) == pytest.approx(2.0)
    pair = np.array([[1.0, np.e ** 2]])
    assert log_average_luminance(pair) == pytest.approx(np.e, rel=1e-5)


def test_gamma_correct_known_values():
    assert gamma_correct(np.array([[0.25]]), gamma=2.0)[0, 0] == \
        pytest.approx(0.5)
    image = np.array([[0.0, 0.2, 1.0]])
    assert np.allclose(gamma_correct(image, gamma=1.0), image)
    assert gamma_correct(image, gamma=2.2)[0, 1] > 0.2  # midtones lift


def test_local_matches_global_on_uniform_image():
    uniform = np.full((25, 25, 3), [0.8, 0.4, 0.2])
    assert np.allclose(local_reinhard(uniform, radius=4),
                       reinhard(uniform), atol=1e-9)


def test_local_preserves_bright_detail():
    scene = np.full((21, 21), 0.1)
    scene[10, 10] = 10.0  # bright spot in a dark room
    local = local_reinhard(scene, radius=2)
    global_out = reinhard(scene)
    assert local[10, 10] > global_out[10, 10]  # detail pushed to white
    # Far from the spot the local result matches the global one.
    assert local[0, 0] == pytest.approx(global_out[0, 0], abs=1e-9)
    # detail_strength=0 keeps only the compressed base: spot dims a lot.
    base_only = local_reinhard(scene, radius=2, detail_strength=0.0)
    assert base_only[10, 10] < global_out[10, 10]


def test_tone_map_dispatch_and_gamma():
    image = np.array([[[3.0, 1.0, 0.2]]])
    assert np.allclose(tone_map(image), reinhard(image))
    assert np.allclose(tone_map(image, method="exponential", exposure=2.0),
                       exponential(image, exposure=2.0))
    assert np.allclose(tone_map(image, method="local", radius=3),
                       local_reinhard(image, radius=3))
    assert np.allclose(tone_map(image, gamma=2.2),
                       gamma_correct(reinhard(image), gamma=2.2))
    assert np.allclose(tone_map(image, white_point=5.0),
                       reinhard(image, white_point=5.0))


def test_monotonic_in_input_brightness():
    ramp = np.linspace(0, 50, 200).reshape(1, -1)
    for method in ("reinhard", "exponential"):
        out = tone_map(ramp, method=method)[0]
        assert np.all(np.diff(out) >= 0)
        assert out[0] == 0.0 and out[-1] > 0.95


def test_invalid_images_rejected():
    for bad in (np.array([[-1.0]]), np.full((3, 3), np.nan),
                np.full((3, 3), np.inf), np.zeros(5), np.zeros((3, 3, 4)),
                np.zeros((0, 3)), "hdr", None):
        with pytest.raises(ValueError):
            reinhard(bad)
    with pytest.raises(ValueError):
        gamma_correct(np.array([[1.5]]))  # gamma input must be LDR


def test_invalid_parameters_rejected():
    image = np.ones((4, 4))
    for call in (lambda: reinhard(image, exposure=0),
                 lambda: reinhard(image, exposure=-1),
                 lambda: reinhard(image, exposure=True),
                 lambda: reinhard(image, white_point=0),
                 lambda: exponential(image, exposure="x"),
                 lambda: gamma_correct(image, gamma=0),
                 lambda: gamma_correct(image, gamma=20),
                 lambda: local_reinhard(image, radius=0),
                 lambda: local_reinhard(image, radius=1.5),
                 lambda: local_reinhard(image, detail_strength=3),
                 lambda: local_reinhard(image, detail_strength=-0.5),
                 lambda: tone_map(image, gamma=-2.2)):
        with pytest.raises(ValueError):
            call()


def test_tone_map_method_validation():
    image = np.ones((4, 4))
    with pytest.raises(ValueError):
        tone_map(image, method="filmic")
    with pytest.raises(ValueError):
        tone_map(image, method=None)
    with pytest.raises(ValueError):
        tone_map(image, method="exponential", white_point=4.0)
    with pytest.raises(ValueError):
        tone_map(image, method="local", white_point=4.0)
