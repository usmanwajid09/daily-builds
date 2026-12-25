"""Tests for unsharp_masking (kernel, blur, sharpening, validation)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from unsharp_masking.unsharp_masking import (
    gaussian_blur,
    gaussian_kernel,
    unsharp_mask,
)


def step_image():
    img = np.full((32, 32), 0.2)
    img[:, 16:] = 0.8
    return img


def test_kernel_normalised_symmetric():
    for radius in (1, 2, 5):
        kernel = gaussian_kernel(radius)
        assert len(kernel) == 2 * radius + 1
        assert kernel.sum() == pytest.approx(1.0)
        assert np.allclose(kernel, kernel[::-1])
        assert kernel[radius] == kernel.max()


def test_kernel_sigma_controls_spread():
    narrow = gaussian_kernel(4, sigma=0.5)
    wide = gaussian_kernel(4, sigma=3.0)
    assert narrow[4] > wide[4]           # narrow peaks higher
    assert wide[0] > narrow[0]           # wide has heavier tails


def test_blur_constant_image_unchanged():
    img = np.full((10, 12), 0.42)
    assert np.allclose(gaussian_blur(img, radius=3), img)
    colour = np.full((8, 8, 3), 0.7)
    assert np.allclose(gaussian_blur(colour), colour)


def test_blur_softens_edge_and_keeps_range():
    img = step_image()
    blurred = gaussian_blur(img, radius=2)
    assert blurred.shape == img.shape
    assert blurred.min() >= 0.2 - 1e-9 and blurred.max() <= 0.8 + 1e-9
    # The jump across the edge is spread out, not a single step.
    assert abs(blurred[16, 16] - blurred[16, 15]) < 0.6
    assert blurred[16, 0] == pytest.approx(0.2)   # far from edge: intact
    assert blurred[16, -1] == pytest.approx(0.8)


def test_blur_impulse_spreads_symmetrically():
    img = np.zeros((15, 15))
    img[7, 7] = 1.0
    blurred = gaussian_blur(img, radius=2)
    assert blurred[7, 7] == blurred.max() < 1.0
    assert np.allclose(blurred, blurred.T)
    assert np.allclose(blurred, blurred[::-1, ::-1])
    assert blurred.sum() == pytest.approx(1.0, abs=1e-9)


def test_unsharp_amount_zero_is_identity_and_copies():
    img = step_image()
    out = unsharp_mask(img, amount=0.0)
    assert np.array_equal(out, img)
    out[0, 0] = 0.99
    assert img[0, 0] == 0.2  # input not aliased/modified


def test_unsharp_constant_image_unchanged():
    img = np.full((10, 10, 3), 0.5)
    assert np.allclose(unsharp_mask(img, radius=3, amount=5.0), img)


def test_unsharp_steepens_edge_with_halo():
    soft = gaussian_blur(step_image(), radius=2)
    sharp = unsharp_mask(soft, radius=2, amount=1.5)
    grad = lambda a: np.abs(np.diff(a, axis=1)).max()
    assert grad(sharp) > grad(soft)
    # Classic halo: undershoot on the dark side, overshoot on the light.
    assert sharp[16, 14] < soft[16, 14]
    assert sharp[16, 17] > soft[16, 17]
    assert sharp.min() >= 0.0 and sharp.max() <= 1.0


def test_unsharp_more_amount_more_detail():
    soft = gaussian_blur(step_image(), radius=2)
    mild = unsharp_mask(soft, amount=0.5)
    strong = unsharp_mask(soft, amount=2.0)
    detail = lambda a: np.abs(a - soft).max()
    assert 0 < detail(mild) < detail(strong)


def test_threshold_spares_small_detail():
    rng = np.random.default_rng(0)
    noisy_flat = np.clip(0.5 + rng.normal(0, 0.01, (32, 32)), 0, 1)
    guarded = unsharp_mask(noisy_flat, amount=3.0, threshold=0.1)
    assert np.allclose(guarded, noisy_flat)  # all detail below threshold
    # But a real edge still gets sharpened with the same threshold.
    edge = unsharp_mask(step_image(), amount=1.0, threshold=0.05)
    assert not np.allclose(edge, step_image())


def test_colour_and_single_channel_shapes():
    rng = np.random.default_rng(1)
    for shape in ((20, 20), (20, 20, 1), (20, 20, 3), (20, 20, 4)):
        img = rng.random(shape)
        out = unsharp_mask(img, radius=2, amount=1.0)
        assert out.shape == shape
        assert out.min() >= 0.0 and out.max() <= 1.0


def test_channels_sharpened_independently():
    img = np.zeros((16, 16, 3))
    img[:, 8:, 0] = 1.0          # edge only in red channel
    img[:, :, 1] = 0.5           # flat green
    out = unsharp_mask(img, amount=1.0)
    assert np.allclose(out[:, :, 1], 0.5)
    assert out[8, 7, 0] < 0.05 and out[8, 8, 0] > 0.95


def test_invalid_image_rejected():
    for bad in (np.zeros((5,)), np.zeros((4, 4, 5)), np.zeros((0, 4)),
                np.full((4, 4), 255.0), np.full((4, 4), -0.1),
                np.full((4, 4), np.nan), np.full((4, 4), np.inf),
                "not an image", None):
        with pytest.raises(ValueError):
            unsharp_mask(bad)
        with pytest.raises(ValueError):
            gaussian_blur(bad)


def test_invalid_parameters_rejected():
    img = step_image()
    for kwargs in ({"radius": 0}, {"radius": -1}, {"radius": 1.5},
                   {"radius": True}, {"amount": -1}, {"amount": np.inf},
                   {"amount": "lots"}, {"threshold": -0.1},
                   {"threshold": 1.5}, {"sigma": 0}, {"sigma": -2}):
        with pytest.raises(ValueError):
            unsharp_mask(img, **kwargs)
    with pytest.raises(ValueError):
        gaussian_kernel(0)
    with pytest.raises(ValueError):
        gaussian_kernel(2, sigma=0)
