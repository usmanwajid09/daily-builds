"""Tests for blackhat_transform."""

import numpy as np
import pytest

from blackhat_transform.model import (
    blackhat_transform,
    closing,
    detect_dark_features,
    dilate,
    erode,
    opening,
)
from blackhat_transform.demo import make_test_image


def test_output_shape_and_dtype():
    image, _, _ = make_test_image()
    response = blackhat_transform(image)
    assert response.shape == image.shape
    assert response.dtype == float


def test_constant_image_gives_zero_response():
    image = np.full((10, 10), 120.0)
    assert np.allclose(blackhat_transform(image), 0.0)


def test_dark_line_detected_and_bright_spot_not():
    image, crack, spot = make_test_image()
    detected = detect_dark_features(image, kernel_size=5)
    assert detected[crack].mean() > 0.9
    assert detected[spot].mean() > 0.9
    # The bright control spot must not be flagged as a dark feature.
    yy, xx = np.mgrid[0:60, 0:80]
    bright = (xx - 60) ** 2 + (yy - 12) ** 2 <= 3 ** 2
    assert not detected[bright].any()


def test_response_value_matches_crack_depth():
    image, crack, _ = make_test_image()
    response = blackhat_transform(image, kernel_size=5)
    # Crack is ~60 on a ~200 background, so the response there is ~140.
    assert response[crack].mean() > 100.0
    assert response[0, 0] < 10.0


def test_closing_fills_dark_pixel():
    image = np.full((7, 7), 200.0)
    image[3, 3] = 50.0
    filled = closing(image, kernel_size=3)
    assert filled[3, 3] == pytest.approx(200.0)


def test_opening_removes_bright_pixel():
    image = np.full((7, 7), 50.0)
    image[3, 3] = 200.0
    opened = opening(image, kernel_size=3)
    assert opened[3, 3] == pytest.approx(50.0)


def test_erode_dilate_are_min_max():
    rng = np.random.default_rng(0)
    image = rng.normal(100.0, 20.0, size=(9, 9))
    assert erode(image, kernel_size=3)[4, 4] == pytest.approx(
        image[3:6, 3:6].min()
    )
    assert dilate(image, kernel_size=3)[4, 4] == pytest.approx(
        image[3:6, 3:6].max()
    )


def test_kernel_size_1_is_identity():
    image, _, _ = make_test_image()
    assert np.allclose(blackhat_transform(image, kernel_size=1), 0.0)
    assert np.array_equal(erode(image, kernel_size=1), image)


def test_even_kernel_raises():
    image, _, _ = make_test_image()
    with pytest.raises(ValueError, match="must be odd"):
        blackhat_transform(image, kernel_size=4)


def test_kernel_smaller_than_1_raises():
    image, _, _ = make_test_image()
    with pytest.raises(ValueError, match=">= 1"):
        blackhat_transform(image, kernel_size=0)


def test_non_integer_kernel_raises():
    image, _, _ = make_test_image()
    with pytest.raises(ValueError, match="must be an integer"):
        blackhat_transform(image, kernel_size=3.5)


def test_non_2d_image_raises():
    with pytest.raises(ValueError, match="2-D"):
        blackhat_transform(np.zeros((5, 5, 3)))


def test_negative_threshold_raises():
    image, _, _ = make_test_image()
    with pytest.raises(ValueError, match="threshold"):
        detect_dark_features(image, threshold=-1.0)


def test_explicit_threshold_controls_detection():
    image, crack, _ = make_test_image()
    loose = detect_dark_features(image, kernel_size=5, threshold=10.0)
    strict = detect_dark_features(image, kernel_size=5, threshold=200.0)
    assert loose[crack].mean() > 0.9
    assert not strict.any()
