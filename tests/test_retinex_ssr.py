import numpy as np
import pytest

from retinex_ssr.retinex import gaussian_blur, gaussian_kernel_1d, retinex_ssr
from retinex_ssr.demo import make_test_image


def test_kernel_sums_to_one_symmetric():
    k = gaussian_kernel_1d(2.0)
    assert k.sum() == pytest.approx(1.0) and np.allclose(k, k[::-1])


def test_blur_constant_unchanged():
    img = np.full((20, 20), 100.0)
    assert np.allclose(gaussian_blur(img, 3.0), 100.0)


def test_blur_preserves_shape_rgb():
    img = np.random.default_rng(0).uniform(0, 255, (16, 20, 3))
    assert gaussian_blur(img, 2.0).shape == img.shape


def test_constant_image_maps_to_offset():
    out = retinex_ssr(np.full((30, 30), 90.0), sigma=10, gain=80, offset=128)
    assert np.allclose(out, 128.0, atol=1e-6)


def test_output_clipped_range():
    out = retinex_ssr(make_test_image())
    assert out.min() >= 0 and out.max() <= 255


def test_reduces_lighting_gradient():
    img = make_test_image()
    out = retinex_ssr(img, sigma=15)
    before = img[:, -16:].mean() / img[:, :16].mean()
    after = out[:, -16:].mean() / out[:, :16].mean()
    assert after < before and after < 1.6


def test_rgb_shape_preserved():
    img = np.stack([make_test_image()] * 3, axis=2)
    assert retinex_ssr(img).shape == img.shape


def test_gain_scales_contrast():
    img = make_test_image()
    low = retinex_ssr(img, gain=20)
    high = retinex_ssr(img, gain=120)
    assert high.std() > low.std()


def test_offset_shifts_output():
    img = np.full((20, 20), 90.0)
    assert retinex_ssr(img, offset=60).mean() == pytest.approx(60.0)
    assert retinex_ssr(img, offset=180).mean() == pytest.approx(180.0)


def test_dark_detail_brightened_relative():
    img = make_test_image()
    out = retinex_ssr(img, sigma=15)
    # Dark left side should end up closer to the bright right side.
    assert out[:, :16].mean() > img[:, :16].mean()


@pytest.mark.parametrize("kwargs", [{"sigma": 0}, {"sigma": -1}, {"gain": 0},
                                    {"gain": "x"}, {"offset": np.nan}])
def test_invalid_params_raise(kwargs):
    with pytest.raises(ValueError):
        retinex_ssr(make_test_image(), **kwargs)


@pytest.mark.parametrize("bad", [np.zeros((5,)), np.zeros((10, 10, 4)),
                                 np.full((10, 10), np.nan), -np.ones((10, 10)),
                                 "nope", None, np.zeros((0, 5))])
def test_invalid_images_raise(bad):
    with pytest.raises(ValueError):
        retinex_ssr(bad)
