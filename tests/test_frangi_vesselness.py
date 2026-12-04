import numpy as np
import pytest

from frangi_vesselness import (
    frangi_vesselness,
    hessian_eigenvalues,
    vessel_mask,
)
from frangi_vesselness.demo import make_test_image

SIGMAS = [1.0, 2.0, 3.0]


def _vessel_image():
    return make_test_image()


# --- flat image -----------------------------------------------------------


def test_flat_image_has_near_zero_vesselness():
    image = np.full((20, 30), 100.0)
    response = frangi_vesselness(image, SIGMAS)
    assert response.max() < 1e-6


def test_black_image_has_zero_vesselness():
    response = frangi_vesselness(np.zeros((15, 15)), [1.0, 2.0])
    assert np.all(response == 0.0)


# --- detection behaviour --------------------------------------------------


def test_vessel_centreline_scores_higher_than_blob_centre():
    image = _vessel_image()
    response = frangi_vesselness(image, SIGMAS)
    centreline = response[30, 15:66].mean()
    blob_centre = response[14:17, 54:57].mean()
    assert centreline > 0.8
    assert centreline > 3.0 * blob_centre


def test_vesselness_in_unit_range():
    image = _vessel_image()
    response = frangi_vesselness(image, SIGMAS)
    assert response.min() >= 0.0
    assert response.max() <= 1.0


def test_output_shape_matches_input():
    image = _vessel_image()
    response = frangi_vesselness(image, SIGMAS)
    assert response.shape == image.shape
    assert response.dtype == np.float64


def test_multi_scale_max_is_at_least_single_scale():
    image = _vessel_image()
    multi = frangi_vesselness(image, SIGMAS)
    single = frangi_vesselness(image, [1.0])
    assert np.all(multi >= single - 1e-12)


def test_hessian_eigenvalues_sorted_by_magnitude():
    image = _vessel_image()
    lambda1, lambda2 = hessian_eigenvalues(image, 2.0)
    assert lambda1.shape == image.shape
    assert lambda2.shape == image.shape
    assert np.all(np.abs(lambda1) <= np.abs(lambda2) + 1e-9)


# --- invalid inputs -------------------------------------------------------


def test_non_2d_image_raises():
    with pytest.raises(ValueError):
        frangi_vesselness(np.zeros((10, 10, 3)), SIGMAS)
    with pytest.raises(ValueError):
        frangi_vesselness(np.zeros(10), SIGMAS)


def test_empty_image_raises():
    with pytest.raises(ValueError):
        frangi_vesselness(np.zeros((0, 0)), SIGMAS)
    with pytest.raises(ValueError):
        frangi_vesselness(np.zeros((0, 5)), SIGMAS)


def test_nan_image_raises():
    image = np.zeros((10, 10))
    image[5, 5] = np.nan
    with pytest.raises(ValueError):
        frangi_vesselness(image, SIGMAS)


def test_invalid_sigma_raises():
    image = np.zeros((10, 10))
    with pytest.raises(ValueError):
        frangi_vesselness(image, [0.0])
    with pytest.raises(ValueError):
        frangi_vesselness(image, [-1.0])
    with pytest.raises(ValueError):
        frangi_vesselness(image, [])
    with pytest.raises(ValueError):
        hessian_eigenvalues(image, 0.0)


def test_invalid_beta_and_c_raise():
    image = np.zeros((10, 10))
    with pytest.raises(ValueError):
        frangi_vesselness(image, [1.0], beta=0.0)
    with pytest.raises(ValueError):
        frangi_vesselness(image, [1.0], beta=-0.5)
    with pytest.raises(ValueError):
        frangi_vesselness(image, [1.0], c=0.0)
    with pytest.raises(ValueError):
        frangi_vesselness(image, [1.0], c=-15.0)


def test_invalid_threshold_raises():
    response = frangi_vesselness(np.zeros((10, 10)), [1.0])
    with pytest.raises(ValueError):
        vessel_mask(response, -0.1)
    with pytest.raises(ValueError):
        vessel_mask(response, 1.1)


# --- mask and determinism -------------------------------------------------


def test_vessel_mask_threshold_behaviour():
    response = frangi_vesselness(_vessel_image(), SIGMAS)
    mask_low = vessel_mask(response, 0.0)
    mask_mid = vessel_mask(response, 0.2)
    mask_high = vessel_mask(response, 1.0)
    assert mask_low.dtype == bool
    assert mask_low.all()
    assert mask_mid.sum() > 0
    assert mask_mid.sum() < mask_low.sum()
    assert mask_high.sum() <= mask_mid.sum()
    # Vessel centreline is inside the mask, blob centre is not.
    assert mask_mid[30, 40]
    assert not mask_mid[15, 55]


def test_determinism():
    image = _vessel_image()
    first = frangi_vesselness(image, SIGMAS)
    second = frangi_vesselness(image, SIGMAS)
    assert np.array_equal(first, second)
