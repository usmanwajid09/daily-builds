import numpy as np
import pytest
from anaglyph_stereo.anaglyph_stereo import (METHODS, luminance,
                                             make_anaglyph, shift_image)


def pair():
    rng = np.random.default_rng(0)
    left = rng.integers(0, 256, (20, 30, 3)).astype(np.uint8)
    right = rng.integers(0, 256, (20, 30, 3)).astype(np.uint8)
    return left, right


def test_true_method_channels():
    left, right = pair()
    out = make_anaglyph(left, right, method="true")
    assert np.array_equal(out[..., 0], left[..., 0])
    assert np.array_equal(out[..., 1], right[..., 1])
    assert np.array_equal(out[..., 2], right[..., 2])


def test_gray_method_channels():
    left, right = pair()
    out = make_anaglyph(left, right, method="gray")
    assert np.allclose(out[..., 0], luminance(left), atol=1)
    assert np.allclose(out[..., 1], luminance(right), atol=1)
    assert np.array_equal(out[..., 1], out[..., 2])


def test_half_color_channels():
    left, right = pair()
    out = make_anaglyph(left, right, method="half-color")
    assert np.array_equal(out[..., 0], left[..., 0])
    assert np.allclose(out[..., 1], luminance(right), atol=1)
    assert np.array_equal(out[..., 1], out[..., 2])


def test_optimized_white_stays_near_white():
    white = np.full((5, 5, 3), 255, dtype=np.uint8)
    out = make_anaglyph(white, white, method="optimized")
    assert np.all(out > 200)


def test_all_methods_shape_and_dtype():
    left, right = pair()
    for method in METHODS:
        out = make_anaglyph(left, right, method=method)
        assert out.shape == left.shape and out.dtype == np.uint8


def test_float_input_roundtrip_scale():
    left, right = pair()
    out = make_anaglyph(left / 255.0, right / 255.0, method="true")
    assert out.dtype == float
    assert out.min() >= 0 and out.max() <= 1
    assert np.allclose(out[..., 0], left[..., 0] / 255.0)


def test_identical_views_gray_is_gray():
    img, _ = pair()
    out = make_anaglyph(img, img, method="gray")
    assert np.array_equal(out[..., 0], out[..., 1])
    assert np.array_equal(out[..., 1], out[..., 2])


def test_disparity_shifts_right_view():
    left = np.zeros((10, 20, 3), dtype=np.uint8)
    right = np.zeros((10, 20, 3), dtype=np.uint8)
    right[:, 10] = 255
    out = make_anaglyph(left, right, method="true", disparity=3)
    # Bright column moves from x=10 to x=7 in the cyan channels.
    assert out[0, 7, 1] == 255 and out[0, 10, 1] == 0


def test_shift_image_positive_and_edge_fill():
    img = np.arange(12).reshape(2, 6)
    out = shift_image(img, 2)
    assert np.array_equal(out[:, 2:], img[:, :-2])
    assert np.array_equal(out[:, :2], np.repeat(img[:, :1], 2, axis=1))


def test_shift_image_negative():
    img = np.arange(12).reshape(2, 6)
    out = shift_image(img, -2)
    assert np.array_equal(out[:, :-2], img[:, 2:])
    assert np.array_equal(out[:, -2:], np.repeat(img[:, -1:], 2, axis=1))


def test_shift_zero_is_copy():
    img = np.arange(12).reshape(2, 6)
    out = shift_image(img, 0)
    assert np.array_equal(out, img) and out is not img


def test_luminance_weights():
    img = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=float)
    assert np.allclose(luminance(img)[0], [76.245, 149.685, 29.07])


def test_validation():
    left, right = pair()
    with pytest.raises(ValueError):
        make_anaglyph(left, right, method="anaglyph-plus")
    with pytest.raises(ValueError):
        make_anaglyph(left, right[:, :10])
    with pytest.raises(ValueError):
        make_anaglyph(left[..., 0], right)
    with pytest.raises(ValueError):
        make_anaglyph(left / 100.0, right / 255.0)  # float > 1
    with pytest.raises(ValueError):
        make_anaglyph(left, right, disparity=1.5)
    with pytest.raises(ValueError):
        shift_image(left, 30)
