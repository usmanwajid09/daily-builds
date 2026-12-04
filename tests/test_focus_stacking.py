"""Tests for focus_stacking."""

import numpy as np
import pytest

from focus_stacking import focus_measure, focus_measures, focus_stack, laplacian
from focus_stacking.demo import gaussian_blur, make_sharp_scene


def _half_sharp_stack():
    """Two images: left sharp/right blurred, and the opposite."""
    sharp = make_sharp_scene()
    blurred = gaussian_blur(sharp, sigma=1.5)
    half = sharp.shape[1] // 2
    img0 = sharp.copy()
    img0[:, half:] = blurred[:, half:]
    img1 = sharp.copy()
    img1[:, :half] = blurred[:, :half]
    return sharp, blurred, img0, img1


def test_identical_images_index_all_zero_and_stacked_equals_input():
    image = make_sharp_scene()
    stacked, index_map = focus_stack([image, image.copy(), image.copy()])
    assert (index_map == 0).all()
    np.testing.assert_array_equal(stacked, image)


def test_sharp_region_chosen_over_blurred_region():
    _, _, img0, img1 = _half_sharp_stack()
    _, index_map = focus_stack([img0, img1])
    # Texture-only strips, away from the disc, rectangle and the seam:
    # left strip must come from image 0, right strip from image 1.
    left = index_map[5:15, 5:35]
    right = index_map[30:50, 55:75]
    assert (left == 0).mean() >= 0.95
    assert (right == 1).mean() >= 0.95


def test_output_shape_matches_input():
    _, _, img0, img1 = _half_sharp_stack()
    stacked, index_map = focus_stack([img0, img1])
    assert stacked.shape == img0.shape
    assert index_map.shape == img0.shape
    assert index_map.dtype.kind == "i"


def test_stacked_is_closer_to_sharp_scene_than_blurred_input():
    sharp, blurred, img0, img1 = _half_sharp_stack()
    stacked, _ = focus_stack([img0, img1, blurred])
    mae_stacked = np.mean(np.abs(stacked - sharp))
    mae_blurred = np.mean(np.abs(blurred - sharp))
    assert mae_stacked < mae_blurred / 10


def test_focus_measure_sharp_beats_blurred():
    sharp, blurred, _, _ = _half_sharp_stack()
    assert focus_measure(sharp).mean() > focus_measure(blurred).mean()


def test_focus_measures_shape_and_values():
    _, _, img0, img1 = _half_sharp_stack()
    measures = focus_measures([img0, img1])
    assert measures.shape == (2,) + img0.shape
    assert (measures >= 0).all()
    # Left strip: image 0 sharper; right strip: image 1 sharper.
    assert measures[0, 5:15, 5:35].mean() > measures[1, 5:15, 5:35].mean()
    assert measures[1, 30:50, 55:75].mean() > measures[0, 30:50, 55:75].mean()


def test_laplacian_of_constant_image_is_zero():
    image = np.full((10, 12), 100.0)
    np.testing.assert_array_equal(laplacian(image), np.zeros((10, 12)))


def test_laplacian_shape_and_edge_response():
    image = np.zeros((20, 20))
    image[5:15, 5:15] = 255.0
    lap = laplacian(image)
    assert lap.shape == image.shape
    # Laplacian responds at the step edge, not in flat areas.
    assert np.abs(lap[10, 5]) > 0
    assert lap[0, 0] == 0.0
    assert lap[10, 10] == 0.0


def test_single_image_raises():
    with pytest.raises(ValueError):
        focus_stack([make_sharp_scene()])


def test_mismatched_shapes_raise():
    with pytest.raises(ValueError):
        focus_stack([np.zeros((10, 10)), np.zeros((10, 11))])


def test_non_2d_image_raises():
    with pytest.raises(ValueError):
        focus_stack([np.zeros((10, 10)), np.zeros((10, 10, 3))])
    with pytest.raises(ValueError):
        laplacian(np.zeros((10, 10, 3)))


def test_nan_image_raises():
    bad = make_sharp_scene()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        focus_stack([bad, make_sharp_scene()])
    with pytest.raises(ValueError):
        focus_measure(bad)


def test_empty_image_raises():
    with pytest.raises(ValueError):
        focus_stack([np.zeros((0, 10)), np.zeros((0, 10))])


def test_even_window_raises():
    _, _, img0, img1 = _half_sharp_stack()
    with pytest.raises(ValueError):
        focus_stack([img0, img1], window=4)
    with pytest.raises(ValueError):
        focus_measure(img0, window=0)
    with pytest.raises(ValueError):
        focus_measure(img0, window=2.5)


def test_determinism():
    _, _, img0, img1 = _half_sharp_stack()
    stacked1, index1 = focus_stack([img0, img1])
    stacked2, index2 = focus_stack([img0, img1])
    np.testing.assert_array_equal(stacked1, stacked2)
    np.testing.assert_array_equal(index1, index2)


def test_window_one_still_stacks():
    _, _, img0, img1 = _half_sharp_stack()
    stacked, index_map = focus_stack([img0, img1], window=1)
    assert stacked.shape == img0.shape
    assert set(np.unique(index_map)) <= {0, 1}
