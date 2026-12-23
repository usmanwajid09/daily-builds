"""Tests for neon_glow_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from neon_glow_filter.neon_glow_filter import (
    NEON_COLOURS,
    apply_neon_glow,
    edge_magnitude,
    gaussian_blur,
    gaussian_kernel,
    make_test_image,
    to_grayscale,
)


def _step_image(size=32):
    image = np.zeros((size, size))
    image[:, size // 2:] = 1.0
    return image


def test_output_shape_and_range():
    out = apply_neon_glow(make_test_image(48, 40))
    assert out.shape == (48, 40, 3)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_grayscale_input_becomes_rgb():
    out = apply_neon_glow(_step_image(), colour="magenta")
    assert out.shape == (32, 32, 3)
    # Magenta glow: red and blue channels rise at the edge, green does not.
    edge_col = out[16, 15]
    assert edge_col[0] > 0.2 and edge_col[2] > 0.2
    assert edge_col[1] < edge_col[0]


def test_flat_image_has_no_glow_only_dimming():
    out = apply_neon_glow(np.full((24, 24, 3), 0.8), background_dim=0.25)
    assert np.allclose(out, 0.2)


def test_edge_magnitude_step_and_flat():
    edges = edge_magnitude(_step_image())
    assert edges.max() == pytest.approx(1.0)
    assert edges[:, 0].max() == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(edge_magnitude(np.full((16, 16), 0.5)), 0.0)


def test_glow_halo_spreads_beyond_edge():
    out = apply_neon_glow(_step_image(64), colour="cyan", sigma=3.0,
                          background_dim=0.0)
    row = out[32, :, 1]  # green channel of cyan
    peak = row.max()
    assert peak > 0.2
    # Halo decays away from the edge but is still visible a few px off.
    assert row[31] > row[26] > row[18] >= 0.0
    assert row[26] > 0.01


def test_larger_sigma_wider_halo():
    image = _step_image(64)
    narrow = apply_neon_glow(image, sigma=0.8, background_dim=0.0)
    wide = apply_neon_glow(image, sigma=4.0, background_dim=0.0)
    assert wide[32, 22, 1] > narrow[32, 22, 1]  # 10 px from the edge
    assert narrow.max() > wide.max()  # same energy, tighter peak


def test_intensity_and_background_dim():
    image = make_test_image(32, 32)
    dim = apply_neon_glow(image, intensity=0.0, background_dim=0.5)
    assert np.allclose(dim, image * 0.5)
    bright = apply_neon_glow(image, intensity=2.0)
    soft = apply_neon_glow(image, intensity=0.5)
    assert bright.mean() > soft.mean()


def test_glow_radius_alias():
    image = make_test_image(32, 32)
    by_radius = apply_neon_glow(image, glow_radius=6.0)
    by_sigma = apply_neon_glow(image, sigma=2.0)
    assert np.allclose(by_radius, by_sigma)
    with pytest.raises(ValueError, match="either sigma or glow_radius"):
        apply_neon_glow(image, sigma=1.0, glow_radius=6.0)


def test_colour_names_and_tuple():
    image = _step_image()
    for name in NEON_COLOURS:
        assert apply_neon_glow(image, colour=name).shape == (32, 32, 3)
    red = apply_neon_glow(image, colour=(1.0, 0.0, 0.0), background_dim=0.0)
    assert red[:, :, 0].max() > 0.3
    assert np.allclose(red[:, :, 1:], 0.0)


def test_uint8_round_trip_kind():
    image = (make_test_image(32, 32) * 255).astype(np.uint8)
    out = apply_neon_glow(image)
    assert out.dtype == np.uint8 and out.shape == (32, 32, 3)


def test_gaussian_kernel_normalised_and_symmetric():
    kernel = gaussian_kernel(2.0)
    assert kernel.sum() == pytest.approx(1.0)
    assert np.allclose(kernel, kernel[::-1])
    assert kernel[len(kernel) // 2] == kernel.max()
    assert len(gaussian_kernel(1.0)) == 7  # radius ceil(3*sigma)


def test_gaussian_blur_preserves_constant_and_spreads_impulse():
    assert np.allclose(gaussian_blur(np.full((20, 20), 0.7), 2.0), 0.7)
    impulse = np.zeros((31, 31))
    impulse[15, 15] = 1.0
    blurred = gaussian_blur(impulse, 2.0)
    assert blurred[15, 15] == blurred.max() < 1.0
    assert blurred[15, 18] > blurred[15, 20] > 0.0  # kernel truncates at 3 sigma
    assert blurred.sum() == pytest.approx(1.0, abs=0.01)


def test_to_grayscale_weights():
    red = np.zeros((4, 4, 3))
    red[:, :, 0] = 1.0
    assert np.allclose(to_grayscale(red), 0.299)
    assert np.allclose(to_grayscale(np.full((4, 4), 0.5)), 0.5)


def test_make_test_image_deterministic():
    a, b = make_test_image(32, 24), make_test_image(32, 24)
    assert a.shape == (32, 24, 3) and np.array_equal(a, b)
    assert a.min() >= 0.0 and a.max() <= 1.0
    with pytest.raises(ValueError):
        make_test_image(4, 32)


def test_invalid_inputs_rejected():
    image = make_test_image(16, 16)
    with pytest.raises(ValueError, match="shape"):
        apply_neon_glow(np.zeros((16, 16, 4)))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        apply_neon_glow(np.full((16, 16), 2.0))
    with pytest.raises(ValueError, match="non-finite"):
        apply_neon_glow(np.full((16, 16), np.nan))
    with pytest.raises(ValueError, match="unknown neon colour"):
        apply_neon_glow(image, colour="chartreuse")
    with pytest.raises(ValueError, match="colour tuple"):
        apply_neon_glow(image, colour=(1.0, 0.0))
    with pytest.raises(ValueError, match="sigma"):
        apply_neon_glow(image, sigma=0.0)
    with pytest.raises(ValueError, match="intensity"):
        apply_neon_glow(image, intensity=-1.0)
    with pytest.raises(ValueError, match="background_dim"):
        apply_neon_glow(image, background_dim=1.5)
    with pytest.raises(ValueError, match="dtype"):
        apply_neon_glow(np.zeros((16, 16), dtype=np.int32))
