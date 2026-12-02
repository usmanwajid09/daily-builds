"""Tests for morphological_gradient."""

import numpy as np
import pytest

from morphological_gradient import (
    dilate,
    edge_pixel_count,
    erode,
    morphological_gradient,
    multiscale_morphological_gradient,
    structuring_element,
)
from morphological_gradient.demo import main as demo_main, make_test_image


def test_constant_image_has_zero_gradient():
    image = np.full((16, 16), 100.0)
    assert np.allclose(morphological_gradient(image), 0.0)


def test_step_edge_gradient_equals_step_height():
    image = np.zeros((20, 20))
    image[:, 10:] = 150.0
    grad = morphological_gradient(image, size=3)
    assert grad.max() == pytest.approx(150.0)
    assert edge_pixel_count(grad) > 0
    # Gradient is zero far from the edge.
    assert grad[0, 0] == 0.0 and grad[0, 19] == 0.0


def test_internal_plus_external_equals_standard():
    image = make_test_image()
    standard = morphological_gradient(image, mode="standard")
    internal = morphological_gradient(image, mode="internal")
    external = morphological_gradient(image, mode="external")
    assert np.allclose(internal + external, standard)


def test_internal_is_zero_on_dark_side():
    image = np.zeros((20, 20))
    image[:, 10:] = 150.0
    internal = morphological_gradient(image, mode="internal")
    # Internal gradient lives on the bright side of the edge (column 10).
    assert internal[0, 10] > 0.0
    assert internal[0, 0] == 0.0
    assert internal[0, 15] == 0.0
    external = morphological_gradient(image, mode="external")
    # External gradient lives on the dark side of the edge (column 9).
    assert external[0, 9] > 0.0
    assert external[0, 15] == 0.0
    assert external[0, 5] == 0.0


def test_structuring_element_shapes():
    assert structuring_element(3, "square").sum() == 9
    assert structuring_element(3, "cross").sum() == 5
    assert structuring_element(5, "disk").sum() == 13
    with pytest.raises(ValueError, match="odd integer"):
        structuring_element(4)
    with pytest.raises(ValueError, match="unknown shape"):
        structuring_element(3, "triangle")


def test_multiscale_is_at_least_single_scale():
    image = make_test_image()
    single = morphological_gradient(image, size=3)
    multi = multiscale_morphological_gradient(image, sizes=(3, 5, 7))
    assert np.all(multi >= single - 1e-9)
    assert multi.max() >= single.max()
    with pytest.raises(ValueError, match="at least one"):
        multiscale_morphological_gradient(image, sizes=())


def test_dilate_erode_bracket_image():
    image = make_test_image()
    assert np.all(dilate(image) >= image - 1e-9)
    assert np.all(erode(image) <= image + 1e-9)


def test_larger_element_gives_wider_gradient():
    image = make_test_image()
    small = morphological_gradient(image, size=3)
    large = morphological_gradient(image, size=7)
    assert edge_pixel_count(large) > edge_pixel_count(small)


def test_rgb_image():
    rgb = np.stack([make_test_image()] * 3, axis=2)
    grad = morphological_gradient(rgb, size=3)
    assert grad.shape == rgb.shape
    assert np.all(grad >= 0)


def test_validation_errors():
    with pytest.raises(ValueError, match="2D"):
        morphological_gradient(np.zeros((4, 4, 4, 4)))
    with pytest.raises(ValueError, match="unknown mode"):
        morphological_gradient(make_test_image(), mode="diagonal")
    with pytest.raises(ValueError, match="threshold"):
        edge_pixel_count(make_test_image(), threshold=-1.0)


def test_demo_runs(capsys):
    demo_main()
    out = capsys.readouterr().out
    assert "multiscale gradient" in out
    assert "#" in out
