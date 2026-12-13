"""Tests for l0_smoothing."""

import numpy as np
import pytest

from l0_smoothing import l0_smoothing
from l0_smoothing.demo import make_test_image

def test_constant_image_unchanged():
    image = np.full((16, 20), 0.42)
    assert np.allclose(l0_smoothing(image), 0.42, atol=1e-6)


def test_output_shape_dtype_finite():
    out = l0_smoothing(make_test_image())
    assert out.shape == (48, 64)
    assert out.dtype == np.float64
    assert np.isfinite(out).all()


def test_noise_reduced_in_flat_regions():
    image = make_test_image()
    out = l0_smoothing(image)
    assert out[:, 2:24].std() < 0.5 * image[:, 2:24].std()
    assert out[:, 40:62].std() < 0.5 * image[:, 40:62].std()


def test_edge_preserved_better_than_noise():
    image = make_test_image()
    out = l0_smoothing(image)
    step = out[:, 40].mean() - out[:, 23].mean()
    assert step > 0.45  # most of the true 0.6 step survives
    assert step > 10 * out[:, 2:24].std()


def test_input_not_mutated():
    image = make_test_image()
    original = image.copy()
    l0_smoothing(image)
    assert np.array_equal(image, original)


def test_list_input_accepted():
    out = l0_smoothing([[0.2] * 8, [0.8] * 8])
    assert out.shape == (2, 8)


def test_rejects_3d_image():
    with pytest.raises(ValueError, match="2-D"):
        l0_smoothing(np.zeros((4, 4, 3)))


def test_rejects_empty_image():
    with pytest.raises(ValueError, match="empty"):
        l0_smoothing(np.zeros((0, 5)))


def test_rejects_non_finite_image():
    image = make_test_image()
    image[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        l0_smoothing(image)

def test_rejects_bad_lambda():
    with pytest.raises(ValueError, match="lambda_"):
        l0_smoothing(make_test_image(), lambda_=0)


def test_rejects_bad_kappa():
    with pytest.raises(ValueError, match="kappa"):
        l0_smoothing(make_test_image(), kappa=1.0)


def test_result_is_nearly_piecewise_constant():
    out = l0_smoothing(make_test_image())
    grad = np.abs(np.diff(out, axis=1))
    assert (grad > 0.01).mean() < 0.05  # sparse nonzero gradients


def test_larger_lambda_removes_more_gradients():
    image = make_test_image(32, 40)
    count = lambda o: int((np.abs(np.diff(o, axis=1)) > 0.01).sum())
    assert count(l0_smoothing(image, lambda_=0.05)) <= \
        count(l0_smoothing(image, lambda_=0.002))


def test_small_image_255_scale():
    out = l0_smoothing(make_test_image(24, 32) * 255.0,
                       lambda_=0.02 * 255.0 ** 2)
    assert out[:, 24].mean() - out[:, 8].mean() > 100.0


def test_tiny_image():
    out = l0_smoothing(np.array([[0.2, 0.8], [0.2, 0.8]]))
    assert out.shape == (2, 2) and np.isfinite(out).all()
