import numpy as np
import pytest

from census_transform.census import (
    census_cost_volume,
    census_transform,
    compute_disparity,
    hamming_distance,
)
from census_transform.demo import TRUE_DISPARITY, make_stereo_pair


def test_flat_image_code_zero():
    codes = census_transform(np.full((10, 12), 0.5), window=(3, 3))
    assert codes.shape == (10, 12)
    assert codes.dtype == np.uint64
    assert (codes == 0).all()


def test_known_3x3_code():
    image = np.arange(9, dtype=np.float64).reshape(3, 3)
    # Centre 4; neighbours 0,1,2,3 darker, 5,6,7,8 brighter
    # -> bits row-major 11110000 = 240.
    assert census_transform(image, window=(3, 3))[1, 1] == 240


def test_bright_centre_all_bits_set():
    image = np.zeros((5, 5))
    image[2, 2] = 1.0
    assert census_transform(image, window=(3, 3))[2, 2] == 0b11111111


def test_dark_centre_no_bits_set():
    image = np.ones((5, 5))
    image[2, 2] = 0.0
    assert census_transform(image, window=(3, 3))[2, 2] == 0


def test_gain_offset_invariance():
    rng = np.random.default_rng(0)
    image = rng.random((20, 25))
    assert np.array_equal(census_transform(image, (5, 5)),
                          census_transform(0.7 * image + 0.2, (5, 5)))


def test_monotonic_transform_invariance():
    rng = np.random.default_rng(1)
    image = rng.random((20, 25))
    assert np.array_equal(census_transform(image, (3, 3)),
                          census_transform(image ** 2, (3, 3)))


def test_uint8_matches_float_order():
    rng = np.random.default_rng(2)
    image = rng.random((15, 15))
    uint8 = (image * 255).astype(np.uint8)
    # Quantisation may merge near-equal neighbours; codes mostly agree.
    dist = hamming_distance(census_transform(image, (3, 3)),
                            census_transform(uint8, (3, 3)))
    assert dist.mean() < 0.5


def test_rectangular_window():
    codes = census_transform(np.random.default_rng(0).random((10, 10)),
                             window=(3, 5))
    assert codes.shape == (10, 10)
    assert codes.max() < 2 ** 14  # 3*5 - 1 = 14 bits


def test_hamming_distance_scalar_and_array():
    assert hamming_distance(0b1010, 0b1001) == 2
    assert hamming_distance(7, 7) == 0
    a = np.array([0, 0b1111], dtype=np.uint64)
    b = np.array([0b1111, 0b1111], dtype=np.uint64)
    assert hamming_distance(a, b).tolist() == [4, 0]


def test_cost_volume_shape_and_inf_border():
    left, right = make_stereo_pair()
    volume = census_cost_volume(left, right, max_disparity=12, window=(5, 5))
    assert volume.shape == (60, 90, 13)
    assert np.isinf(volume[:, 0, 1:]).all()  # col - d < 0
    assert np.isfinite(volume[:, 20, :]).all()


def test_disparity_recovers_true_shift():
    left, right = make_stereo_pair()
    disparity = compute_disparity(left, right, max_disparity=12, window=(5, 5))
    interior = disparity[5:-5, 15:-5]
    assert np.median(interior) == TRUE_DISPARITY
    assert np.mean(interior == TRUE_DISPARITY) > 0.9


def test_disparity_zero_for_identical_images():
    rng = np.random.default_rng(4)
    image = rng.random((30, 40))
    disparity = compute_disparity(image, image, max_disparity=8, window=(5, 5))
    assert np.mean(disparity[:, 10:] == 0) > 0.9


def test_cost_at_true_disparity_is_zero():
    left, right = make_stereo_pair()
    volume = census_cost_volume(left, right, max_disparity=12, window=(5, 5))
    # Interior: census invariance makes the true match exact.
    assert (volume[5:-5, 15:-5, TRUE_DISPARITY] == 0).all()


def test_invalid_window_raises():
    image = np.zeros((10, 10))
    with pytest.raises(ValueError):
        census_transform(image, window=(4, 4))  # even
    with pytest.raises(ValueError):
        census_transform(image, window=(9, 9))  # 80 bits > 64
    with pytest.raises(ValueError):
        census_transform(image, window=(1, 1))


def test_invalid_stereo_inputs_raise():
    with pytest.raises(ValueError):
        compute_disparity(np.zeros((10, 10)), np.zeros((10, 12)), 4)
    with pytest.raises(ValueError):
        compute_disparity(np.zeros((10, 10)), np.zeros((10, 10)), 10)
    with pytest.raises(ValueError):
        census_transform(np.zeros((10, 10, 3)))
    with pytest.raises(ValueError):
        hamming_distance(-1, 0)
