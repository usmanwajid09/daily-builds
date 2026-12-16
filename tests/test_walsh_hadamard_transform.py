import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Tests for walsh_hadamard_transform."""

import numpy as np
import pytest

from walsh_hadamard_transform.walsh_hadamard_transform import (
    energy_fraction,
    fwht_1d,
    hadamard_matrix,
    iwht2,
    psnr,
    reconstruct_with_fraction,
    truncate_coefficients,
    wht2,
)
from walsh_hadamard_transform.demo import make_smooth_image


def test_hadamard_matrix_entries_and_orthogonality():
    matrix = hadamard_matrix(8)
    assert matrix.shape == (8, 8)
    assert np.allclose(np.abs(matrix), 1.0 / np.sqrt(8))
    assert np.allclose(matrix @ matrix.T, np.eye(8))
    assert np.allclose(matrix, matrix.T)


def test_hadamard_matrix_order_one_and_invalid_orders():
    assert np.allclose(hadamard_matrix(1), [[1.0]])
    for bad in (0, 3, 6, -2, 4.0, "4", True):
        with pytest.raises(ValueError, match="order"):
            hadamard_matrix(bad)


def test_fwht_1d_matches_matrix_and_is_self_inverse():
    signal = np.random.default_rng(0).normal(size=16)
    coeffs = fwht_1d(signal)
    assert np.allclose(coeffs, hadamard_matrix(16) @ signal)
    assert np.allclose(fwht_1d(coeffs), signal)


def test_constant_image_has_only_dc_coefficient():
    image = np.full((8, 8), 50.0)
    coeffs = wht2(image)
    assert coeffs[0, 0] == pytest.approx(50.0 * 8.0)  # c * sqrt(H*W)
    assert np.allclose(coeffs[0, 1:], 0.0)
    assert np.allclose(coeffs[1:, :], 0.0)


def test_round_trip_random_image():
    image = np.random.default_rng(1).random((32, 32)) * 255.0
    assert np.allclose(iwht2(wht2(image)), image, atol=1e-9)


def test_rectangular_power_of_two_image():
    image = np.random.default_rng(2).random((4, 16)) * 255.0
    coeffs = wht2(image)
    assert coeffs.shape == image.shape
    assert np.allclose(iwht2(coeffs), image, atol=1e-9)


def test_parseval_energy_preserved():
    image = np.random.default_rng(3).normal(size=(16, 16)) * 40.0
    coeffs = wht2(image)
    assert np.sum(coeffs ** 2) == pytest.approx(np.sum(image ** 2))


def test_linearity():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(8, 8))
    b = rng.normal(size=(8, 8))
    assert np.allclose(wht2(2.0 * a - 3.0 * b),
                       2.0 * wht2(a) - 3.0 * wht2(b))


def test_truncate_keep_all_is_identity_and_input_untouched():
    coeffs = wht2(np.random.default_rng(5).random((8, 8)) * 255.0)
    original = coeffs.copy()
    assert np.allclose(truncate_coefficients(coeffs, 1.0), coeffs)
    truncate_coefficients(coeffs, 0.1)
    assert np.array_equal(coeffs, original)


def test_truncate_keeps_requested_count_of_largest():
    coeffs = np.arange(64.0).reshape(8, 8)  # magnitudes 0..63
    truncated = truncate_coefficients(coeffs, 0.25)  # keep 16
    assert np.count_nonzero(truncated) == 16
    assert truncated.min() == 0.0
    assert np.all(truncated[truncated != 0] >= 48.0)


def test_energy_fraction_bounds_and_constant_image():
    coeffs = wht2(np.full((8, 8), 50.0))
    # All energy is in the single DC coefficient.
    assert energy_fraction(coeffs, 1.0 / 64.0) == pytest.approx(1.0)
    random_coeffs = wht2(np.random.default_rng(6).random((16, 16)))
    fraction = energy_fraction(random_coeffs, 0.1)
    assert 0.0 < fraction < 1.0
    assert energy_fraction(np.zeros((4, 4)), 0.5) == 0.0


def test_smooth_image_compacts_and_reconstructs_well():
    image = make_smooth_image(64)
    coeffs = wht2(image)
    assert energy_fraction(coeffs, 0.05) > 0.95
    assert psnr(image, reconstruct_with_fraction(image, 0.05)) > 25.0


def test_reconstruction_improves_with_keep_fraction():
    image = make_smooth_image(64)
    psnrs = [psnr(image, reconstruct_with_fraction(image, f))
             for f in (0.01, 0.05, 0.25)]
    assert psnrs[0] < psnrs[1] < psnrs[2]
    assert np.allclose(reconstruct_with_fraction(image, 1.0), image,
                       atol=1e-9)


def test_psnr_identical_is_inf_and_mismatch_raises():
    image = np.full((4, 4), 100.0)
    assert psnr(image, image) == float("inf")
    with pytest.raises(ValueError, match="shape mismatch"):
        psnr(image, np.zeros((4, 8)))


def test_invalid_image_raises():
    with pytest.raises(ValueError, match="powers of two"):
        wht2(np.zeros((6, 8)))
    with pytest.raises(ValueError, match="2-D"):
        wht2(np.zeros((4, 4, 3)))
    with pytest.raises(ValueError, match="empty"):
        wht2(np.zeros((0, 4)))
    with pytest.raises(ValueError, match="finite"):
        wht2(np.array([[np.nan] * 4] * 4))


def test_invalid_fraction_raises():
    coeffs = np.ones((4, 4))
    for bad in (0.0, -0.1, 1.5, float("nan"), "0.5", True):
        with pytest.raises(ValueError, match="keep_fraction"):
            truncate_coefficients(coeffs, bad)
