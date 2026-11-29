"""Tests for image_compression_dct."""
import numpy as np
import pytest

from image_compression_dct.compression import (
    JPEG_LUMINANCE_TABLE,
    compress,
    dct2,
    dct_matrix,
    idct2,
    psnr,
    quantization_table,
)


def make_image():
    rr, cc = np.ogrid[:64, :64]
    img = 60.0 + 1.5 * rr + 1.0 * cc
    img[20:40, 20:40] = 230.0
    img[:, 48:64:2] = 200.0
    return np.clip(img, 0, 255)


def test_dct_matrix_is_orthonormal():
    matrix = dct_matrix(8)
    assert np.allclose(matrix @ matrix.T, np.eye(8), atol=1e-12)


def test_dct_idct_roundtrip():
    rng = np.random.default_rng(3)
    block = rng.uniform(0, 255, (8, 8))
    assert np.allclose(idct2(dct2(block)), block, atol=1e-9)


def test_dct_of_constant_block_only_dc():
    block = np.full((8, 8), 100.0)
    coeffs = dct2(block)
    assert coeffs[0, 0] == pytest.approx(800.0)
    assert np.allclose(coeffs[1:, :], 0.0, atol=1e-9)
    assert np.allclose(coeffs[:, 1:], 0.0, atol=1e-9)


def test_dct2_non_square_raises():
    with pytest.raises(ValueError):
        dct2(np.zeros((8, 4)))


def test_psnr_identical_images_is_inf():
    assert psnr(make_image(), make_image()) == float("inf")


def test_psnr_known_value():
    original = np.full((8, 8), 100.0)
    noisy = np.full((8, 8), 110.0)
    # MSE = 100, PSNR = 10*log10(255^2/100).
    assert psnr(original, noisy) == pytest.approx(
        10 * np.log10(255.0 ** 2 / 100.0)
    )


def test_psnr_shape_mismatch_raises():
    with pytest.raises(ValueError):
        psnr(np.zeros((8, 8)), np.zeros((8, 16)))


def test_quantization_table_quality_50_is_standard():
    assert np.array_equal(quantization_table(50), JPEG_LUMINANCE_TABLE)


def test_quantization_table_quality_100_is_all_ones():
    assert np.all(quantization_table(100) == 1)


def test_quantization_table_lower_quality_is_coarser():
    assert np.all(quantization_table(10) >= quantization_table(90))


def test_quantization_table_invalid_quality_raises():
    for bad in (0, 101, -5):
        with pytest.raises(ValueError):
            quantization_table(bad)


def test_compress_preserves_shape_and_range():
    img = make_image()
    recon, _ = compress(img, quality=50)
    assert recon.shape == img.shape
    assert recon.min() >= 0 and recon.max() <= 255


def test_higher_quality_means_higher_psnr():
    img = make_image()
    _, info90 = compress(img, quality=90)
    _, info50 = compress(img, quality=50)
    _, info10 = compress(img, quality=10)
    assert info90["psnr_db"] > info50["psnr_db"] > info10["psnr_db"]


def test_lower_quality_means_higher_ratio():
    img = make_image()
    _, info90 = compress(img, quality=90)
    _, info50 = compress(img, quality=50)
    _, info10 = compress(img, quality=10)
    assert info10["compression_ratio"] > info50["compression_ratio"]
    assert info50["compression_ratio"] > info90["compression_ratio"]


def test_quality_50_psnr_above_35_db():
    _, info = compress(make_image(), quality=50)
    assert info["psnr_db"] > 35.0


def test_compress_non_multiple_of_8_shape():
    rng = np.random.default_rng(5)
    img = rng.uniform(0, 255, (10, 13))
    recon, info = compress(img, quality=50)
    assert recon.shape == (10, 13)
    assert np.isfinite(info["psnr_db"])


def test_compress_flat_image_near_lossless():
    img = np.full((32, 32), 128.0)
    _, info = compress(img, quality=50)
    assert info["psnr_db"] > 60.0
    assert info["compression_ratio"] > 20.0


def test_compress_invalid_quality_raises():
    with pytest.raises(ValueError):
        compress(make_image(), quality=0)


def test_compress_1d_raises():
    with pytest.raises(ValueError):
        compress(np.zeros(64))


def test_info_counts_are_consistent():
    _, info = compress(make_image(), quality=50)
    assert 0 < info["nonzero_coefficients"] <= info["total_coefficients"]
    assert info["total_coefficients"] == 64 * 64
    assert info["estimated_bytes"] == info["nonzero_coefficients"] + 64
