import numpy as np
import pytest

from frei_chen_operator.frei_chen import (
    edge_angle,
    edge_magnitude,
    edge_ratio,
    frei_chen_masks,
    frei_chen_responses,
    subspace_energies,
)
from frei_chen_operator.demo import make_test_image


def test_masks_shape():
    assert frei_chen_masks().shape == (9, 3, 3)


def test_masks_orthonormal():
    masks = frei_chen_masks().reshape(9, 9)
    assert np.allclose(masks @ masks.T, np.eye(9), atol=1e-12)


def test_responses_shape():
    responses = frei_chen_responses(make_test_image())
    assert responses.shape == (9, 60, 80)


def test_flat_image_zero_edge():
    image = np.full((20, 20), 0.7)
    assert np.allclose(edge_magnitude(image), 0, atol=1e-12)
    assert np.allclose(edge_ratio(image), 0, atol=1e-12)


def test_zero_image_ratio_zero_not_nan():
    ratio = edge_ratio(np.zeros((10, 10)))
    assert np.isfinite(ratio).all() and (ratio == 0).all()


def test_edge_ratio_in_unit_interval():
    rng = np.random.default_rng(0)
    ratio = edge_ratio(rng.random((30, 30)))
    assert (ratio >= 0).all() and (ratio <= 1).all()


def test_step_edge_has_high_ratio():
    image = np.zeros((40, 40))
    image[:, 20:] = 1.0
    # An ideal step puts 1/4 of neighbourhood energy in the edge
    # subspace (the rest is mostly the average/brightness term).
    assert edge_ratio(image)[20, 20] == pytest.approx(0.25)
    assert edge_ratio(image)[20, 5] == pytest.approx(0, abs=1e-12)


def test_edge_ratio_contrast_invariant():
    strong = make_test_image(1.0)
    faint = make_test_image(0.05)
    assert edge_ratio(strong)[15, 40] == pytest.approx(
        edge_ratio(faint)[15, 40], abs=1e-9)


def test_edge_magnitude_scales_with_contrast():
    strong = edge_magnitude(make_test_image(1.0)).max()
    faint = edge_magnitude(make_test_image(0.1)).max()
    assert strong == pytest.approx(10 * faint, rel=1e-9)


def test_subspace_energies_sum_to_neighbourhood_energy():
    rng = np.random.default_rng(1)
    image = rng.random((12, 12))
    edge, line, average = subspace_energies(image)
    # Interior pixel (5, 5): total energy = sum of squared 3x3 patch.
    patch_energy = np.sum(image[4:7, 4:7] ** 2)
    assert edge[5, 5] + line[5, 5] + average[5, 5] == pytest.approx(patch_energy)


def test_edge_angle_vertical_edge_points_east():
    image = np.zeros((40, 40))
    image[:, 20:] = 1.0
    assert edge_angle(image)[20, 20] == pytest.approx(0.0, abs=1e-9)


def test_edge_angle_horizontal_edge_points_south():
    image = np.zeros((40, 40))
    image[20:, :] = 1.0
    assert edge_angle(image)[20, 20] == pytest.approx(np.pi / 2, abs=1e-9)


def test_average_response_on_flat_image():
    responses = frei_chen_responses(np.full((9, 9), 2.0))
    # Average mask sums to 3, so response is 3 * value.
    assert np.allclose(responses[8], 6.0)


@pytest.mark.parametrize("bad", [np.ones((5, 5, 3)), np.array([]),
                                 np.full((4, 4), np.inf), np.ones(5)])
def test_invalid_images_rejected(bad):
    with pytest.raises(ValueError):
        edge_magnitude(bad)
