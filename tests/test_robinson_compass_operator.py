import numpy as np
import pytest

from robinson_compass_operator.robinson import (
    DIRECTIONS,
    direction_map,
    edge_maps,
    magnitude_map,
    robinson_masks,
    robinson_responses,
)
from robinson_compass_operator.demo import make_test_image


def test_masks_shape_and_opposites():
    masks = robinson_masks()
    assert masks.shape == (8, 3, 3)
    for k in range(4):
        assert np.array_equal(masks[k + 4], -masks[k])


def test_masks_sum_to_zero():
    assert np.allclose(robinson_masks().sum(axis=(1, 2)), 0)


def test_responses_shape():
    assert robinson_responses(make_test_image()).shape == (8, 60, 80)


def test_flat_image_zero_magnitude():
    assert np.allclose(magnitude_map(np.full((20, 20), 0.5)), 0)


def test_vertical_edge_direction_east():
    image = np.zeros((40, 40))
    image[:, 20:] = 1.0
    magnitude, direction = edge_maps(image)
    assert direction[20, 20] == 0
    assert magnitude[20, 20] == pytest.approx(4.0)


def test_horizontal_edge_direction_south():
    image = np.zeros((40, 40))
    image[20:, :] = 1.0
    assert direction_map(image)[20, 20] == 90


def test_reversed_edge_direction_west():
    image = np.ones((40, 40))
    image[:, 20:] = 0.0
    assert direction_map(image)[20, 20] == 180


def test_diagonal_edge_direction():
    # Intensity increasing towards the south-east corner.
    rows, cols = np.mgrid[0:40, 0:40]
    image = ((rows + cols) > 40).astype(float)
    assert direction_map(image)[20, 20] == 45


def test_direction_values_are_compass_points():
    rng = np.random.default_rng(0)
    directions = direction_map(rng.random((25, 25)))
    assert set(np.unique(directions)).issubset(set(DIRECTIONS))


def test_magnitude_nonnegative_and_matches_max_response():
    rng = np.random.default_rng(2)
    image = rng.random((25, 25))
    magnitude = magnitude_map(image)
    assert (magnitude >= 0).all()
    assert np.allclose(magnitude, robinson_responses(image).max(axis=0))


def test_magnitude_scales_with_contrast():
    image = make_test_image()
    assert magnitude_map(2 * image).max() == pytest.approx(
        2 * magnitude_map(image).max())


def test_rectangle_left_and_top_edges():
    magnitude, direction = edge_maps(make_test_image())
    assert direction[30, 25] == 0    # left edge: bright to the right
    assert direction[15, 40] == 90   # top edge: bright below
    assert magnitude[5, 5] == pytest.approx(0.0)


@pytest.mark.parametrize("bad", [np.ones((5, 5, 3)), np.array([]),
                                 np.full((4, 4), np.nan), np.ones(5)])
def test_invalid_images_rejected(bad):
    with pytest.raises(ValueError):
        magnitude_map(bad)
