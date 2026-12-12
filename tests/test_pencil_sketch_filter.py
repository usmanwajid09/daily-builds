import numpy as np
import pytest
from pencil_sketch_filter.pencil_sketch_filter import (
    colour_pencil_sketch, dodge_blend, gaussian_blur, gaussian_kernel,
    pencil_sketch, to_grayscale)


def scene():
    img = np.full((60, 80, 3), 0.85)
    img[20:40, 25:55] = [0.3, 0.3, 0.3]   # dark rectangle
    img[45:55, 10:70] = [0.6, 0.2, 0.2]
    return img


def test_flat_image_is_blank_paper():
    img = np.full((30, 30), 0.6)
    out = pencil_sketch(img, sigma=4)
    assert np.allclose(out, 1.0, atol=1e-6)


def test_edges_leave_dark_strokes():
    out = pencil_sketch(scene(), sigma=4)
    assert out.shape == (60, 80)
    assert out.min() < 0.5                 # strokes exist
    assert out[2, 2] > 0.95                # flat background ~ paper
    assert out[20, 40] < out[2, 2]         # rectangle edge darker


def test_sketch_range_and_dtype_float():
    out = pencil_sketch(scene())
    assert out.min() >= 0 and out.max() <= 1


def test_uint8_input():
    img = (scene() * 255).astype(np.uint8)
    out = pencil_sketch(img, sigma=4)
    assert out.dtype == np.uint8 and out.shape == (60, 80)
    assert out[2, 2] > 240


def test_grayscale_input_accepted():
    gray = to_grayscale(scene())
    out = pencil_sketch(gray, sigma=4)
    assert out.shape == gray.shape
    assert np.allclose(out, pencil_sketch(scene(), sigma=4))


def test_colour_sketch_keeps_tint():
    out = colour_pencil_sketch(scene(), sigma=4)
    assert out.shape == (60, 80, 3)
    # Red band region keeps a reddish tint (R > G) in the sketch.
    assert out[50, 40, 0] > out[50, 40, 1]
    assert out[2, 2].min() > 0.95


def test_shade_darkens():
    img = scene()
    light = pencil_sketch(img, sigma=4, shade=0.5)
    dark = pencil_sketch(img, sigma=4, shade=2.0)
    assert dark.mean() < light.mean()


def test_dodge_blend_math():
    front = np.array([[0.0, 0.5, 1.0]])
    back = np.array([[0.4, 0.4, 0.4]])
    assert np.allclose(dodge_blend(front, back), [[0.4, 0.8, 1.0]])
    assert dodge_blend(np.array([[1.0]]), np.array([[0.0]]))[0, 0] == 0.0


def test_gaussian_kernel_normalised_symmetric():
    k = gaussian_kernel(2.0)
    assert np.isclose(k.sum(), 1.0)
    assert np.allclose(k, k[::-1])
    assert k[len(k) // 2] == k.max()


def test_gaussian_blur_smooths_and_preserves_constant():
    const = np.full((20, 20), 0.5)
    assert np.allclose(gaussian_blur(const, sigma=3), 0.5)
    step = np.zeros((20, 20)); step[:, 10:] = 1.0
    blurred = gaussian_blur(step, sigma=2)
    assert 0.1 < blurred[10, 9] < 0.5 < blurred[10, 11] < 0.9


def test_to_grayscale_weights():
    img = np.array([[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]])
    assert np.allclose(to_grayscale(img)[0], [0.299, 0.587, 0.114])


def test_validation():
    with pytest.raises(ValueError):
        pencil_sketch(np.full((10, 10), 2.0))       # float out of [0,1]
    with pytest.raises(ValueError):
        pencil_sketch(scene(), shade=0)
    with pytest.raises(ValueError):
        colour_pencil_sketch(np.zeros((10, 10)))    # needs colour
    with pytest.raises(ValueError):
        gaussian_blur(np.zeros((10, 10)), sigma=0)
    with pytest.raises(ValueError):
        dodge_blend(np.zeros((3, 3)), np.zeros((4, 4)))
    with pytest.raises(ValueError):
        pencil_sketch(np.zeros((10, 10, 4)))
