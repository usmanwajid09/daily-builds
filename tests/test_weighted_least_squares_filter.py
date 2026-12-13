"""Tests for weighted_least_squares_filter."""

import numpy as np
import pytest

from weighted_least_squares_filter import (affinity_weights,
                                            weighted_least_squares_filter)
from weighted_least_squares_filter.demo import make_test_image

def test_constant_image_unchanged():
    image = np.full((16, 20), 0.42)
    assert np.allclose(weighted_least_squares_filter(image), 0.42, atol=1e-6)


def test_output_shape_dtype_finite():
    out = weighted_least_squares_filter(make_test_image())
    assert out.shape == (48, 64)
    assert out.dtype == np.float64
    assert np.isfinite(out).all()


def test_noise_reduced_in_flat_regions():
    image = make_test_image()
    out = weighted_least_squares_filter(image)
    assert out[:, 2:24].std() < 0.5 * image[:, 2:24].std()
    assert out[:, 40:62].std() < 0.5 * image[:, 40:62].std()


def test_edge_preserved_better_than_noise():
    image = make_test_image()
    out = weighted_least_squares_filter(image)
    step = out[:, 40].mean() - out[:, 23].mean()
    assert step > 0.45  # most of the true 0.6 step survives
    assert step > 10 * out[:, 2:24].std()


def test_input_not_mutated():
    image = make_test_image()
    original = image.copy()
    weighted_least_squares_filter(image)
    assert np.array_equal(image, original)


def test_list_input_accepted():
    out = weighted_least_squares_filter([[0.2] * 8, [0.8] * 8])
    assert out.shape == (2, 8)


def test_rejects_3d_image():
    with pytest.raises(ValueError, match="2-D"):
        weighted_least_squares_filter(np.zeros((4, 4, 3)))


def test_rejects_empty_image():
    with pytest.raises(ValueError, match="empty"):
        weighted_least_squares_filter(np.zeros((0, 5)))


def test_rejects_non_finite_image():
    image = make_test_image()
    image[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        weighted_least_squares_filter(image)

def test_rejects_bad_lambda_alpha_eps():
    image = make_test_image()
    with pytest.raises(ValueError, match="lambda_"):
        weighted_least_squares_filter(image, lambda_=-1)
    with pytest.raises(ValueError, match="alpha"):
        weighted_least_squares_filter(image, alpha=0)
    with pytest.raises(ValueError, match="eps"):
        weighted_least_squares_filter(image, eps=0)


def test_zero_lambda_is_identity():
    image = make_test_image()
    assert np.array_equal(weighted_least_squares_filter(image, lambda_=0),
                          image)


def test_affinity_shapes_and_edge_drop():
    image = np.full((10, 12), 0.2); image[:, 6:] = 0.8
    a_x, a_y = affinity_weights(image)
    assert a_x.shape == (10, 11) and a_y.shape == (9, 12)
    assert a_x[:, 5].max() < 0.01 * a_x[:, 0].min()  # tiny across edge


def test_stronger_lambda_smooths_flat_region_more():
    image = make_test_image()
    weak = weighted_least_squares_filter(image, lambda_=0.02)
    strong = weighted_least_squares_filter(image, lambda_=0.2)
    assert strong[:, 2:24].std() < weak[:, 2:24].std()


def test_single_column_image():
    out = weighted_least_squares_filter(np.linspace(0, 1, 12)[:, None])
    assert out.shape == (12, 1) and np.isfinite(out).all()
