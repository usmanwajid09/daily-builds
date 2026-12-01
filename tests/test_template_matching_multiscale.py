"""Tests for template_matching_multiscale."""

import numpy as np
import pytest

from template_matching_multiscale.model import (
    downsample,
    match_template,
    match_template_multiscale,
    ncc_map,
    resize_image,
)
from template_matching_multiscale.demo import make_scene, make_template


def test_half_scale_template_found_exactly():
    template = make_template()
    scene, _ = make_scene(template, 47, 63, 0.5)
    result = match_template_multiscale(
        scene, template, scales=(0.4, 0.5, 0.6, 0.75, 1.0, 1.5))
    assert result["x"] == 47
    assert result["y"] == 63
    assert result["scale"] == 0.5
    assert result["score"] > 0.99


def test_full_scale_template_found():
    template = make_template()
    scene, _ = make_scene(template, 30, 20, 1.0)
    result = match_template_multiscale(scene, template, scales=(0.5, 1.0, 2.0))
    assert (result["x"], result["y"]) == (30, 20)
    assert result["scale"] == 1.0
    assert result["score"] > 0.99


def test_double_scale_template_found():
    template = make_template()
    scene, _ = make_scene(template, 10, 10, 2.0)
    result = match_template_multiscale(scene, template, scales=(1.0, 1.5, 2.0))
    assert (result["x"], result["y"]) == (10, 10)
    assert result["scale"] == 2.0
    assert result["score"] > 0.99


def test_noisy_scene_still_found_within_one_pixel():
    template = make_template()
    rng = np.random.default_rng(7)
    scene, _ = make_scene(template, 55, 40, 0.5, seed=7)
    # Extra noise on top of the planted scene (but not inside the patch).
    noisy = scene + rng.normal(0.0, 2.0, size=scene.shape)
    result = match_template_multiscale(
        noisy, template, scales=(0.5, 0.75, 1.0))
    assert abs(result["x"] - 55) <= 1
    assert abs(result["y"] - 40) <= 1
    assert result["score"] > 0.9


def test_ncc_map_exact_match_scores_one():
    template = make_template()
    scene, _ = make_scene(template, 10, 10, 1.0)
    scores = ncc_map(scene, template)
    assert scores.shape == (81, 101)
    assert scores[10, 10] == pytest.approx(1.0, abs=1e-9)
    assert scores.max() == pytest.approx(1.0, abs=1e-9)


def test_ncc_map_flat_window_scores_zero():
    image = np.full((10, 10), 50.0)
    template = np.arange(9.0).reshape(3, 3)
    scores = ncc_map(image, template)
    assert np.all(scores == 0.0)


def test_resize_constant_image_unchanged():
    image = np.full((8, 8), 42.0)
    assert np.allclose(resize_image(image, 0.5), 42.0)
    assert resize_image(image, 2.0).shape == (16, 16)


def test_resize_bad_scale_raises():
    with pytest.raises(ValueError, match="scale must be positive"):
        resize_image(np.zeros((4, 4)), 0.0)


def test_downsample_halves_and_averages():
    image = np.array([[1.0, 3.0, 5.0, 7.0],
                      [2.0, 4.0, 6.0, 8.0]])
    out = downsample(image)
    assert out.shape == (1, 2)
    assert out[0, 0] == pytest.approx(2.5)
    assert out[0, 1] == pytest.approx(6.5)


def test_template_larger_than_image_raises():
    with pytest.raises(ValueError, match="larger than image"):
        ncc_map(np.zeros((5, 5)), np.zeros((6, 6)))


def test_empty_scales_raises():
    template = make_template()
    scene, _ = make_scene(template, 10, 10, 1.0)
    with pytest.raises(ValueError, match="scales must not be empty"):
        match_template_multiscale(scene, template, scales=())


def test_non_2d_image_raises():
    with pytest.raises(ValueError, match="2-D"):
        match_template(np.zeros((5, 5, 3)), np.zeros((2, 2)))


def test_single_scale_match_helper():
    template = make_template()
    scene, _ = make_scene(template, 25, 35, 1.0)
    x, y, score = match_template(scene, template)
    assert (x, y) == (25, 35)
    assert score > 0.99
