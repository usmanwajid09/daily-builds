import numpy as np
import pytest
from detail_enhance_filter.detail_enhance_filter import (
    base_detail_decomposition, bilateral_smooth, detail_enhance)


def textured():
    yy, xx = np.mgrid[0:40, 0:60]
    img = 0.5 + 0.08 * np.sin(xx / 2.5) * np.cos(yy / 3.0)
    img[:, 30:] += 0.3
    return np.clip(img, 0, 1)


def test_boost_one_is_identity():
    img = textured()
    assert np.allclose(detail_enhance(img, boost=1.0), img, atol=1e-9)


def test_boost_zero_is_base():
    img = textured()
    base, _ = base_detail_decomposition(img)
    assert np.allclose(detail_enhance(img, boost=0.0), base)


def test_decomposition_reconstructs():
    img = textured()
    base, detail = base_detail_decomposition(img)
    assert np.allclose(base + detail, img)


def test_boost_amplifies_texture():
    img = textured()
    out = detail_enhance(img, boost=3.0, sigma_range=0.08)
    assert out[:, :25].std() > img[:, :25].std() * 1.3


def test_edge_preserved_no_halo():
    img = textured()
    out = detail_enhance(img, boost=2.0, sigma_range=0.08)
    # Step across the edge survives; no big overshoot next to it.
    assert out[20, 33] - out[20, 26] > 0.25
    assert out.max() <= img.max() and out.min() >= img.min()


def test_bilateral_smooths_flat_noise():
    rng = np.random.default_rng(0)
    noisy = 0.5 + rng.normal(0, 0.05, (30, 30))
    out = bilateral_smooth(noisy, sigma_spatial=2.0, sigma_range=0.2)
    assert out.std() < noisy.std() * 0.6


def test_bilateral_preserves_step():
    img = np.zeros((20, 20)); img[:, 10:] = 1.0
    out = bilateral_smooth(img, sigma_spatial=2.0, sigma_range=0.1)
    assert out[10, 8] < 0.05 and out[10, 11] > 0.95


def test_constant_image_unchanged():
    img = np.full((15, 15), 0.7)
    assert np.allclose(detail_enhance(img, boost=3.0), 0.7)


def test_colour_image():
    img = np.stack([textured()] * 3, axis=-1)
    out = detail_enhance(img, boost=2.0, sigma_range=0.08)
    assert out.shape == img.shape
    assert np.allclose(out[..., 0], out[..., 1])


def test_uint8_roundtrip():
    img = (textured() * 255).astype(np.uint8)
    out = detail_enhance(img, boost=2.0, sigma_range=25)
    assert out.dtype == np.uint8 and out.shape == img.shape
    assert np.allclose(detail_enhance(img, boost=1.0, sigma_range=25),
                       img, atol=1)


def test_validation():
    img = textured()
    with pytest.raises(ValueError):
        detail_enhance(img, boost=-1)
    with pytest.raises(ValueError):
        bilateral_smooth(img, sigma_spatial=0)
    with pytest.raises(ValueError):
        bilateral_smooth(img, sigma_range=-0.1)
    with pytest.raises(ValueError):
        bilateral_smooth(np.zeros((10, 10, 4)))
    with pytest.raises(ValueError):
        bilateral_smooth(img, radius=0)


def test_smaller_sigma_range_preserves_more_detail_in_base():
    img = textured()
    base_tight, _ = base_detail_decomposition(img, sigma_range=0.02)
    base_loose, _ = base_detail_decomposition(img, sigma_range=0.5)
    # Tight range sigma: base follows the image closely (small detail).
    assert np.abs(img - base_tight).mean() < np.abs(img - base_loose).mean()


def test_detail_layer_near_zero_in_flat_region():
    img = np.full((25, 25), 0.4)
    img[10:15, 10:15] = 0.9
    _, detail = base_detail_decomposition(img, sigma_range=0.05)
    assert np.abs(detail[:5, :5]).max() < 1e-9
