"""Tests for domain_transform_filter."""

import numpy as np
import pytest

from domain_transform_filter import domain_transform_filter
from domain_transform_filter.demo import make_test_image

def test_constant_image_unchanged():
    image = np.full((16, 20), 0.42)
    assert np.allclose(domain_transform_filter(image), 0.42, atol=1e-6)


def test_output_shape_dtype_finite():
    out = domain_transform_filter(make_test_image())
    assert out.shape == (48, 64)
    assert out.dtype == np.float64
    assert np.isfinite(out).all()


def test_noise_reduced_in_flat_regions():
    image = make_test_image()
    out = domain_transform_filter(image)
    assert out[:, 2:24].std() < 0.5 * image[:, 2:24].std()
    assert out[:, 40:62].std() < 0.5 * image[:, 40:62].std()


def test_edge_preserved_better_than_noise():
    image = make_test_image()
    out = domain_transform_filter(image)
    step = out[:, 40].mean() - out[:, 23].mean()
    assert step > 0.45  # most of the true 0.6 step survives
    assert step > 10 * out[:, 2:24].std()


def test_input_not_mutated():
    image = make_test_image()
    original = image.copy()
    domain_transform_filter(image)
    assert np.array_equal(image, original)


def test_list_input_accepted():
    out = domain_transform_filter([[0.2] * 8, [0.8] * 8])
    assert out.shape == (2, 8)


def test_rejects_3d_image():
    with pytest.raises(ValueError, match="2-D"):
        domain_transform_filter(np.zeros((4, 4, 3)))


def test_rejects_empty_image():
    with pytest.raises(ValueError, match="empty"):
        domain_transform_filter(np.zeros((0, 5)))


def test_rejects_non_finite_image():
    image = make_test_image()
    image[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        domain_transform_filter(image)

def test_rejects_bad_sigma_s():
    with pytest.raises(ValueError, match="sigma_s"):
        domain_transform_filter(make_test_image(), sigma_s=0)


def test_rejects_bad_sigma_r():
    with pytest.raises(ValueError, match="sigma_r"):
        domain_transform_filter(make_test_image(), sigma_r=-0.1)


def test_rejects_bad_iterations():
    with pytest.raises(ValueError, match="iterations"):
        domain_transform_filter(make_test_image(), iterations=0)


def test_smaller_sigma_r_preserves_edge_more():
    image = make_test_image()
    tight = domain_transform_filter(image, sigma_r=0.05)
    loose = domain_transform_filter(image, sigma_r=5.0)
    jump = lambda o: o[:, 32].mean() - o[:, 31].mean()
    assert jump(tight) > jump(loose)


def test_255_scale():
    out = domain_transform_filter(make_test_image() * 255.0, sigma_r=100.0)
    assert out[:, 40].mean() - out[:, 23].mean() > 100.0
    assert out[:, 2:24].std() < 8.0


def test_single_row_image():
    out = domain_transform_filter(np.linspace(0, 1, 16)[None, :])
    assert out.shape == (1, 16) and np.isfinite(out).all()
