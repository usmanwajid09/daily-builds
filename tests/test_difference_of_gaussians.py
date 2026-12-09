import numpy as np
import pytest

from difference_of_gaussians.dog import (
    detect_blobs,
    dog_response,
    gaussian_blur,
    gaussian_kernel1d,
    zero_crossings,
)
from difference_of_gaussians.demo import DISCS, make_test_image


def _disc(centre=(30, 30), radius=8, value=1.0, background=0.0, shape=(60, 60)):
    image = np.full(shape, background)
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]]
    image[(rows - centre[0]) ** 2 + (cols - centre[1]) ** 2 <= radius ** 2] = value
    return image


def test_kernel_sums_to_one_and_symmetric():
    kernel = gaussian_kernel1d(1.5)
    assert kernel.sum() == pytest.approx(1.0)
    assert np.allclose(kernel, kernel[::-1])
    assert (kernel > 0).all()
    assert len(kernel) == 2 * int(np.ceil(3 * 1.5)) + 1


def test_kernel_explicit_radius():
    assert len(gaussian_kernel1d(2.0, radius=2)) == 5
    assert gaussian_kernel1d(2.0, radius=0) == pytest.approx([1.0])


def test_blur_preserves_constant_image():
    image = np.full((20, 25), 0.7)
    assert np.allclose(gaussian_blur(image, 2.0), image)


def test_blur_spreads_impulse_and_preserves_mass():
    image = np.zeros((31, 31))
    image[15, 15] = 1.0
    blurred = gaussian_blur(image, 1.0)
    assert blurred[15, 15] == blurred.max()
    assert blurred[15, 15] < 1.0
    assert blurred.sum() == pytest.approx(1.0, abs=1e-6)


def test_dog_flat_image_is_zero():
    assert np.allclose(dog_response(np.full((20, 20), 0.5), 1.0, 1.6), 0.0)


def test_dog_bright_disc_positive_centre():
    response = dog_response(_disc(), 3.0, 4.8)
    assert response[30, 30] > 0.1
    assert response[30, 30] >= 0.98 * response.max()


def test_dog_dark_disc_negative_centre():
    response = dog_response(_disc(value=0.0, background=1.0), 3.0, 4.8)
    assert response[30, 30] < -0.1
    assert response[30, 30] <= 0.98 * response.min()


def test_dog_uint8_scales_with_amplitude():
    image = _disc()
    float_resp = dog_response(image, 1.0, 1.6)
    uint8_resp = dog_response((image * 255).astype(np.uint8), 1.0, 1.6)
    assert np.allclose(uint8_resp, 255 * float_resp)


def test_detect_single_bright_blob():
    blobs = detect_blobs(_disc(radius=6), threshold=0.05)
    assert len(blobs) == 1
    row, col, sigma, response = blobs[0]
    assert (row, col) == (30, 30)
    assert response > 0.05
    assert sigma in (1.0, 1.6, 2.56, 4.1)


def test_detect_dark_blob_only_with_dark_polarity():
    image = _disc(value=0.0, background=1.0, radius=6)
    # Bright polarity may fire on the rim ring, but never at the centre.
    bright = detect_blobs(image, polarity="bright", threshold=0.05)
    assert all((r, c) != (30, 30) for r, c, _s, _resp in bright)
    blobs = detect_blobs(image, polarity="dark", threshold=0.05)
    assert len(blobs) == 1
    assert blobs[0][:2] == (30, 30)
    assert blobs[0][3] < 0


def test_demo_image_finds_all_three_discs():
    blobs = detect_blobs(make_test_image(), polarity="both", threshold=0.05)
    assert len(blobs) == 3
    assert sorted((r, c) for r, c, _s, _resp in blobs) == \
        sorted((r, c) for r, c, _rad, _v in DISCS)


def test_constant_image_has_no_blobs():
    assert detect_blobs(np.full((30, 30), 0.5), polarity="both") == []


def test_high_threshold_suppresses_blobs():
    assert detect_blobs(_disc(), threshold=10.0) == []


def test_zero_crossings_on_step_edge():
    image = np.zeros((20, 20))
    image[:, 10:] = 1.0
    crossings = zero_crossings(dog_response(image, 1.0, 1.6))
    assert crossings[:, 8:12].any()
    assert not crossings[:, :5].any()
    assert not crossings[:, 15:].any()


def test_zero_crossings_of_flat_response_empty():
    assert not zero_crossings(np.zeros((10, 10))).any()


def test_invalid_sigmas_raise():
    with pytest.raises(ValueError):
        gaussian_kernel1d(0)
    with pytest.raises(ValueError):
        dog_response(np.zeros((10, 10)), 1.6, 1.0)  # sigma2 <= sigma1
    with pytest.raises(ValueError):
        detect_blobs(np.zeros((10, 10)), sigmas=(2.0, 1.0))
    with pytest.raises(ValueError):
        detect_blobs(np.zeros((10, 10)), ratio=1.0)


def test_invalid_image_and_polarity_raise():
    with pytest.raises(ValueError):
        dog_response(np.zeros((10, 10, 3)), 1.0, 1.6)
    with pytest.raises(ValueError):
        gaussian_blur(np.array([[np.nan]]), 1.0)
    with pytest.raises(ValueError):
        detect_blobs(np.zeros((10, 10)), polarity="grey")
    with pytest.raises(ValueError):
        detect_blobs(np.zeros((10, 10)), threshold=-1)
