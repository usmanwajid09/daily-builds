"""Tests for fast_global_smoother."""

import numpy as np
import pytest

from fast_global_smoother import fast_global_smoother
from fast_global_smoother.demo import make_test_image

def test_constant_image_unchanged():
    image = np.full((16, 20), 0.42)
    assert np.allclose(fast_global_smoother(image), 0.42, atol=1e-6)


def test_output_shape_dtype_finite():
    out = fast_global_smoother(make_test_image())
    assert out.shape == (48, 64)
    assert out.dtype == np.float64
    assert np.isfinite(out).all()


def test_noise_reduced_in_flat_regions():
    image = make_test_image()
    out = fast_global_smoother(image)
    assert out[:, 2:24].std() < 0.5 * image[:, 2:24].std()
    assert out[:, 40:62].std() < 0.5 * image[:, 40:62].std()


def test_edge_preserved_better_than_noise():
    image = make_test_image()
    out = fast_global_smoother(image)
    step = out[:, 40].mean() - out[:, 23].mean()
    assert step > 0.45  # most of the true 0.6 step survives
    assert step > 10 * out[:, 2:24].std()


def test_input_not_mutated():
    image = make_test_image()
    original = image.copy()
    fast_global_smoother(image)
    assert np.array_equal(image, original)


def test_list_input_accepted():
    out = fast_global_smoother([[0.2] * 8, [0.8] * 8])
    assert out.shape == (2, 8)


def test_rejects_3d_image():
    with pytest.raises(ValueError, match="2-D"):
        fast_global_smoother(np.zeros((4, 4, 3)))


def test_rejects_empty_image():
    with pytest.raises(ValueError, match="empty"):
        fast_global_smoother(np.zeros((0, 5)))


def test_rejects_non_finite_image():
    image = make_test_image()
    image[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fast_global_smoother(image)

def test_rejects_bad_lambda_sigma_iterations():
    image = make_test_image()
    with pytest.raises(ValueError, match="lambda_"):
        fast_global_smoother(image, lambda_=-1)
    with pytest.raises(ValueError, match="sigma"):
        fast_global_smoother(image, sigma=0)
    with pytest.raises(ValueError, match="iterations"):
        fast_global_smoother(image, iterations=0)


def test_zero_lambda_is_identity():
    image = make_test_image()
    assert np.array_equal(fast_global_smoother(image, lambda_=0), image)


def test_stronger_lambda_smooths_more():
    image = make_test_image()
    weak = fast_global_smoother(image, lambda_=1.0)
    strong = fast_global_smoother(image, lambda_=100.0)
    assert strong[:, 2:24].std() < weak[:, 2:24].std()


def test_smaller_sigma_preserves_edge_more():
    image = make_test_image()
    tight = fast_global_smoother(image, sigma=0.02)
    loose = fast_global_smoother(image, sigma=1.0)
    jump = lambda o: o[:, 32].mean() - o[:, 31].mean()
    assert jump(tight) > jump(loose)


def test_255_scale():
    out = fast_global_smoother(make_test_image() * 255.0, sigma=25.0)
    assert out[:, 40].mean() - out[:, 23].mean() > 130.0


def test_single_row_and_column():
    assert fast_global_smoother(np.linspace(0, 1, 16)[None, :]).shape == (1, 16)
    assert fast_global_smoother(np.linspace(0, 1, 16)[:, None]).shape == (16, 1)
