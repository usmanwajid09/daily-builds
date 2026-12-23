"""Tests for blueprint_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from blueprint_filter.blueprint_filter import (
    DEFAULT_BLUE,
    apply_blueprint,
    line_coverage,
    make_test_image,
    sobel_edge_magnitude,
    to_grayscale,
)


def test_output_shape_and_range():
    out = apply_blueprint(make_test_image(50, 37))
    assert out.shape == (50, 37, 3)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_white_paper_becomes_blueprint_blue():
    out = apply_blueprint(np.ones((16, 16)))
    assert np.allclose(out, np.array(DEFAULT_BLUE))
    # Blue channel dominates the ground, as a blueprint should.
    assert out[0, 0, 2] > out[0, 0, 1] > out[0, 0, 0]
    assert line_coverage(out) == pytest.approx(0.0)


def test_black_ink_becomes_near_white_line():
    out = apply_blueprint(np.zeros((16, 16)))
    expected = np.array(DEFAULT_BLUE) \
        + (1.0 - np.array(DEFAULT_BLUE)) * 0.85
    assert np.allclose(out, expected)
    assert out.min() > 0.85
    assert line_coverage(out) == pytest.approx(1.0)


def test_darker_original_renders_brighter():
    means = [apply_blueprint(np.full((16, 16), tone),
                             edge_strength=0.0).mean()
             for tone in (1.0, 0.75, 0.5, 0.25, 0.0)]
    assert means == sorted(means)
    assert means[-1] > means[0] + 0.4


def test_custom_blue_tone():
    teal = (0.0, 0.4, 0.45)
    out = apply_blueprint(np.ones((8, 8)), blue_tone=teal)
    assert np.allclose(out, np.array(teal))
    assert line_coverage(out, blue_tone=teal) == pytest.approx(0.0)
    dark = apply_blueprint(np.zeros((8, 8)), blue_tone=teal)
    assert dark.mean() > out.mean()


def test_sobel_flat_and_step():
    assert np.allclose(sobel_edge_magnitude(np.full((16, 16), 0.5)), 0.0)
    step = np.zeros((32, 32))
    step[:, 16:] = 1.0
    edges = sobel_edge_magnitude(step)
    assert edges.max() == pytest.approx(1.0)      # full step -> 1.0
    assert edges[16, 15] == pytest.approx(1.0)    # at the boundary
    assert edges[16, 4] == pytest.approx(0.0)     # flat interior
    assert edges[16, 28] == pytest.approx(0.0)
    # A gentler step gives a proportionally gentler magnitude.
    gentle = np.full((32, 32), 0.25)
    gentle[:, 16:] = 0.75
    assert sobel_edge_magnitude(gentle).max() == pytest.approx(0.5)


def test_edge_overlay_brightens_boundary():
    # Mid-gray on both sides of a faint step: tones barely differ,
    # so any bright boundary line must come from the edge overlay.
    image = np.full((32, 32), 0.45)
    image[:, 16:] = 0.55
    plain = apply_blueprint(image, edge_strength=0.0)
    edged = apply_blueprint(image, edge_strength=2.0)
    assert edged[16, 15].mean() > plain[16, 15].mean() + 0.05
    assert edged[16, 16].mean() > plain[16, 16].mean() + 0.05
    # Flat interiors are untouched by the overlay.
    assert np.allclose(edged[16, 4], plain[16, 4])
    assert np.allclose(edged[16, 28], plain[16, 28])


def test_edge_strength_scales_overlay():
    image = make_test_image(48, 48)
    means = [apply_blueprint(image, edge_strength=s).mean()
             for s in (0.0, 0.5, 1.0, 2.0, 3.0)]
    assert means == sorted(means)
    assert means[-1] > means[0]


def test_disc_outline_is_bright():
    image = make_test_image(64, 64)  # dark disc on gradients
    out = apply_blueprint(image)
    # Disc centre (dark in the original) is bright linework...
    assert out[32, 32].mean() > 0.7
    # ...while a bright corner stays close to the blue ground.
    assert out[0, 63, 2] > out[0, 63, 0]


def test_grayscale_matches_rgb_grey():
    gray = np.tile(np.linspace(0.05, 0.95, 32), (32, 1))
    rgb = np.stack([gray] * 3, axis=2)
    assert np.allclose(apply_blueprint(gray), apply_blueprint(rgb))
    assert np.allclose(sobel_edge_magnitude(gray),
                       sobel_edge_magnitude(rgb))


def test_uint8_input_gives_uint8_output():
    image = (make_test_image(32, 32) * 255).astype(np.uint8)
    out = apply_blueprint(image)
    assert out.dtype == np.uint8
    assert out.shape == (32, 32, 3)
    white = apply_blueprint(np.full((8, 8), 255, dtype=np.uint8))
    expected = np.round(np.array(DEFAULT_BLUE) * 255).astype(np.uint8)
    assert (white[0, 0] == expected).all()


def test_input_not_mutated_and_deterministic():
    image = make_test_image(24, 24)
    copy = image.copy()
    first = apply_blueprint(image)
    assert (image == copy).all()
    assert (first == apply_blueprint(image)).all()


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
    for bad in ((0.1, 0.2), (0.1, 0.2, 0.3, 0.4), (2.0, 0.0, 0.0),
                (-0.1, 0.0, 0.0), (np.nan, 0.0, 0.0), "blue", 0.5, None):
        with pytest.raises(ValueError):
            apply_blueprint(image, blue_tone=bad)
    for bad in (-0.1, 3.1, np.nan, np.inf, "strong", True, None):
        with pytest.raises(ValueError):
            apply_blueprint(image, edge_strength=bad)


def test_invalid_images_rejected():
    with pytest.raises(ValueError):
        apply_blueprint(np.zeros((16, 16, 4)))
    with pytest.raises(ValueError):
        apply_blueprint(np.zeros((16,)))
    with pytest.raises(ValueError):
        apply_blueprint(np.empty((0, 4)))
    with pytest.raises(ValueError):
        apply_blueprint(np.full((8, 8), np.inf))
    with pytest.raises(ValueError):
        apply_blueprint(np.full((8, 8, 3), -0.5))
    with pytest.raises(ValueError):
        apply_blueprint(np.zeros((8, 8), dtype=np.int32))
    with pytest.raises(ValueError):
        sobel_edge_magnitude(np.zeros((8, 8, 4)))
