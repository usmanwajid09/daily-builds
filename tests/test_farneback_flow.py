"""Tests for farneback_flow."""

import numpy as np
import pytest

from farneback_flow import (
    farneback_flow,
    flow_magnitude,
    mean_flow_in_mask,
    polynomial_expansion,
    warp_image,
)
from farneback_flow.demo import main as demo_main, make_test_image, shift_image


def _sinusoid(height=48, width=64, amplitude=60.0):
    yy, xx = np.mgrid[0:height, 0:width]
    return 100.0 + amplitude * np.sin(0.30 * xx) * np.cos(0.25 * yy)


def _interior(shape):
    mask = np.zeros(shape, dtype=bool)
    mask[6:-6, 6:-6] = True
    return mask


def test_zero_motion_flow_is_zero():
    image = make_test_image()
    flow = farneback_flow(image, image)
    assert flow.shape == image.shape + (2,)
    assert flow_magnitude(flow).max() < 1e-6


def test_translation_recovered_on_texture():
    img1 = _sinusoid()
    img2 = shift_image(img1, 3, 2)
    flow = farneback_flow(img1, img2, window=5, pyramid_levels=2, iterations=2)
    mask = _interior(img1.shape)
    mean_flow = mean_flow_in_mask(flow, mask)
    assert mean_flow[0] == pytest.approx(3.0, abs=0.8)
    assert mean_flow[1] == pytest.approx(2.0, abs=0.8)
    err = np.sqrt(((flow[mask] - np.array([3.0, 2.0])) ** 2).sum(axis=1))
    assert float(np.mean(err < 1.0)) > 0.7


def test_negative_translation_recovered():
    img1 = _sinusoid()
    img2 = shift_image(img1, -2, 1)
    flow = farneback_flow(img1, img2, window=5, pyramid_levels=2, iterations=2)
    mean_flow = mean_flow_in_mask(flow, _interior(img1.shape))
    assert mean_flow[0] == pytest.approx(-2.0, abs=0.8)
    assert mean_flow[1] == pytest.approx(1.0, abs=0.8)


def test_polynomial_expansion_recovers_quadratic():
    height, width = 30, 30
    yy, xx = np.mgrid[0:height, 0:width]
    image = 2 + 3 * xx + 4 * yy + 5 * xx ** 2 + 6 * yy ** 2 + 7 * xx * yy
    a_mat, b_vec, c = polynomial_expansion(image.astype(float), window=5)
    assert np.allclose(a_mat[10, 10], [[5.0, 3.5], [3.5, 6.0]], atol=1e-8)
    assert np.allclose(b_vec[10, 10], [173.0, 194.0], atol=1e-8)
    assert c[10, 10] == pytest.approx(1872.0, abs=1e-6)


def test_warp_image_identity_and_shift():
    image = np.zeros((10, 12))
    image[4, 5] = 100.0
    zero_flow = np.zeros((10, 12, 2))
    assert np.allclose(warp_image(image, zero_flow), image)
    # Sampling img at (x-2, y-1) moves the bright pixel to (5, 7):
    # warped[5, 7] = img[5-1, 7-2] = img[4, 5] = 100.
    flow = np.zeros((10, 12, 2))
    flow[..., 0] = -2.0
    flow[..., 1] = -1.0
    warped = warp_image(image, flow)
    assert warped[5, 7] == pytest.approx(100.0)
    assert warped[4, 5] == pytest.approx(0.0)


def test_flow_magnitude():
    flow = np.zeros((4, 5, 2))
    flow[..., 0] = 3.0
    flow[..., 1] = 4.0
    assert np.allclose(flow_magnitude(flow), 5.0)
    with pytest.raises(ValueError, match="shape"):
        flow_magnitude(np.zeros((4, 5, 3)))


def test_mean_flow_in_mask_validation():
    flow = np.zeros((8, 8, 2))
    mask = np.zeros((8, 8), dtype=bool)
    with pytest.raises(ValueError, match="at least one True"):
        mean_flow_in_mask(flow, mask)
    with pytest.raises(ValueError, match="mask must have shape"):
        mean_flow_in_mask(flow, np.zeros((4, 4), dtype=bool))


def test_mismatched_shapes_raise():
    with pytest.raises(ValueError, match="same shape"):
        farneback_flow(np.zeros((8, 8)), np.zeros((8, 9)))


def test_parameter_validation():
    img = _sinusoid()
    with pytest.raises(ValueError, match="2D grayscale"):
        farneback_flow(np.zeros((8, 8, 3)), np.zeros((8, 8, 3)))
    with pytest.raises(ValueError, match="window"):
        farneback_flow(img, img, window=4)
    with pytest.raises(ValueError, match="pyramid_levels"):
        farneback_flow(img, img, pyramid_levels=0)
    with pytest.raises(ValueError, match="iterations"):
        farneback_flow(img, img, iterations=0)


def test_demo_runs(capsys):
    demo_main()
    out = capsys.readouterr().out
    assert "Mean flow (interior)" in out
    assert "Zero-motion max flow magnitude" in out
