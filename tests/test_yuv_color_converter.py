import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Tests for yuv_color_converter."""

import numpy as np
import pytest

from yuv_color_converter.yuv_color_converter import (
    chroma_subsample_roundtrip,
    psnr,
    rgb_to_yuv,
    subsample_420,
    upsample_420,
    yuv_to_rgb,
)
from yuv_color_converter.demo import make_colour_scene


def pixel(r, g, b):
    return np.array([[[r, g, b]]], dtype=np.float64)


def test_black_and_white():
    assert np.allclose(rgb_to_yuv(pixel(0, 0, 0))[0, 0], [0, 0, 0])
    assert np.allclose(rgb_to_yuv(pixel(255, 255, 255))[0, 0],
                       [255, 0, 0], atol=1e-6)


def test_pure_red_known_values():
    y, u, v = rgb_to_yuv(pixel(255, 0, 0))[0, 0]
    assert y == pytest.approx(0.299 * 255.0)
    assert u == pytest.approx(0.492 * (0.0 - y), abs=0.5)
    assert v == pytest.approx(0.877 * (255.0 - y), abs=0.5)


def test_grey_has_zero_chroma():
    image = np.full((4, 6, 3), 128.0)
    yuv = rgb_to_yuv(image)
    assert np.allclose(yuv[:, :, 0], 128.0)
    assert np.allclose(yuv[:, :, 1:], 0.0, atol=1e-9)


def test_round_trip_random_image_is_exact():
    rng = np.random.default_rng(0)
    image = rng.random((16, 20, 3)) * 255.0
    assert np.allclose(yuv_to_rgb(rgb_to_yuv(image)), image, atol=1e-6)


def test_output_shape_and_dtype():
    image = np.random.default_rng(1).random((8, 8, 3)) * 255.0
    yuv = rgb_to_yuv(image)
    assert yuv.shape == image.shape
    assert yuv.dtype == np.float64
    assert np.isfinite(yuv).all()


def test_yuv_to_rgb_clips_out_of_gamut():
    yuv = pixel(128, 0, 150)  # extreme V pushes R past 255
    clipped = yuv_to_rgb(yuv, clip=True)
    unclipped = yuv_to_rgb(yuv, clip=False)
    assert clipped.max() <= 255.0 and clipped.min() >= 0.0
    assert unclipped[0, 0, 0] > 255.0


def test_subsample_plane_shapes_and_saving():
    yuv = rgb_to_yuv(make_colour_scene(64))
    y_plane, u_plane, v_plane = subsample_420(yuv)
    assert y_plane.shape == (64, 64)
    assert u_plane.shape == (32, 32)
    assert v_plane.shape == (32, 32)
    total = y_plane.size + u_plane.size + v_plane.size
    assert total == 1.5 * 64 * 64


def test_subsample_averages_each_2x2_chroma_block():
    yuv = np.zeros((2, 2, 3))
    yuv[:, :, 0] = 100.0
    yuv[:, :, 1] = [[0.0, 10.0], [20.0, 30.0]]
    yuv[:, :, 2] = [[-40.0, -20.0], [0.0, 20.0]]
    y_plane, u_plane, v_plane = subsample_420(yuv)
    assert np.allclose(y_plane, 100.0)
    assert u_plane[0, 0] == pytest.approx(15.0)
    assert v_plane[0, 0] == pytest.approx(-10.0)


def test_upsample_replicates_chroma_over_block():
    y_plane = np.full((4, 4), 90.0)
    u_plane = np.array([[1.0, 2.0], [3.0, 4.0]])
    v_plane = np.array([[-1.0, -2.0], [-3.0, -4.0]])
    yuv = upsample_420(y_plane, u_plane, v_plane)
    assert yuv.shape == (4, 4, 3)
    assert np.allclose(yuv[:2, :2, 1], 1.0)
    assert np.allclose(yuv[2:, 2:, 1], 4.0)
    assert np.allclose(yuv[:2, 2:, 2], -2.0)
    assert np.allclose(yuv[:, :, 0], 90.0)


def test_420_roundtrip_constant_colour_is_exact():
    image = np.zeros((16, 16, 3))
    image[:, :] = [200.0, 80.0, 40.0]
    assert np.allclose(chroma_subsample_roundtrip(image), image,
                       atol=1e-6)


def test_420_roundtrip_smooth_scene_high_psnr_checkerboard_low():
    image = make_colour_scene(64)
    subsampled = chroma_subsample_roundtrip(image)
    assert subsampled.shape == image.shape
    assert psnr(image[:36], subsampled[:36]) > 30.0
    assert (psnr(image[40:56, 8:24], subsampled[40:56, 8:24])
            < psnr(image[:36], subsampled[:36]) - 10.0)


def test_luma_untouched_by_subsampling():
    image = make_colour_scene(64)
    y_before = rgb_to_yuv(image)[:36, :30, 0]
    y_after = rgb_to_yuv(chroma_subsample_roundtrip(image))[:36, :30, 0]
    assert np.allclose(y_before, y_after, atol=1.0)


def test_psnr_identical_is_inf_and_mismatch_raises():
    image = np.full((4, 4, 3), 100.0)
    assert psnr(image, image) == float("inf")
    with pytest.raises(ValueError, match="shape mismatch"):
        psnr(image, np.zeros((4, 8, 3)))


def test_input_not_mutated():
    image = np.random.default_rng(2).random((8, 8, 3)) * 255.0
    original = image.copy()
    chroma_subsample_roundtrip(image)
    assert np.array_equal(image, original)


def test_invalid_rgb_raises():
    with pytest.raises(ValueError, match="HxWx3"):
        rgb_to_yuv(np.zeros((8, 8)))
    with pytest.raises(ValueError, match="HxWx3"):
        rgb_to_yuv(np.zeros((8, 8, 4)))
    with pytest.raises(ValueError, match="empty"):
        rgb_to_yuv(np.zeros((0, 8, 3)))
    with pytest.raises(ValueError, match="finite"):
        rgb_to_yuv(np.full((4, 4, 3), np.nan))
    with pytest.raises(ValueError, match=r"\[0, 255\]"):
        rgb_to_yuv(np.full((4, 4, 3), 300.0))


def test_invalid_subsample_and_upsample_raise():
    with pytest.raises(ValueError, match="even dimensions"):
        subsample_420(np.zeros((63, 64, 3)))
    with pytest.raises(ValueError, match="half of"):
        upsample_420(np.zeros((8, 8)), np.zeros((8, 8)), np.zeros((4, 4)))
    with pytest.raises(ValueError, match="Y \\(luma\\)"):
        yuv_to_rgb(pixel(300, 0, 0))
