import numpy as np
import pytest

from homomorphic_filter.homomorphic import homomorphic_filter, homomorphic_kernel
from homomorphic_filter.demo import make_test_image


def test_kernel_dc_is_gamma_l():
    k = homomorphic_kernel((32, 32), gamma_l=0.5, gamma_h=2.0, cutoff=10)
    assert k[0, 0] == pytest.approx(0.5)


def test_kernel_approaches_gamma_h_far_from_centre():
    k = homomorphic_kernel((128, 128), gamma_l=0.5, gamma_h=2.0, cutoff=5)
    assert k.max() > 1.9 and k.max() <= 2.0


def test_kernel_shape():
    assert homomorphic_kernel((20, 30)).shape == (20, 30)


def test_identity_when_gammas_one():
    img = make_test_image()
    out = homomorphic_filter(img, gamma_l=1.0, gamma_h=1.0, cutoff=10)
    assert np.allclose(out, img, atol=1e-6)


def test_output_clipped_range():
    out = homomorphic_filter(make_test_image(), gamma_l=0.3, gamma_h=3.0, cutoff=8)
    assert out.min() >= 0 and out.max() <= 255


def test_reduces_lighting_gradient():
    img = make_test_image()
    out = homomorphic_filter(img, gamma_l=0.4, gamma_h=1.8, cutoff=12)
    before = img[:, -16:].mean() / img[:, :16].mean()
    after = out[:, -16:].mean() / max(out[:, :16].mean(), 1e-9)
    assert after < before


def test_rgb_shape_preserved():
    img = np.stack([make_test_image()] * 3, axis=2)
    assert homomorphic_filter(img).shape == img.shape


def test_constant_image_stays_roughly_constant():
    out = homomorphic_filter(np.full((32, 32), 100.0), gamma_l=0.5, gamma_h=2.0)
    assert out.std() < 1e-6


def test_gamma_l_attenuates_mean():
    img = make_test_image()
    out = homomorphic_filter(img, gamma_l=0.3, gamma_h=1.0, cutoff=10)
    assert out.mean() < img.mean()


def test_detail_boost_increases_local_contrast():
    img = make_test_image()
    plain = homomorphic_filter(img, gamma_l=1.0, gamma_h=1.0, cutoff=10)
    boosted = homomorphic_filter(img, gamma_l=1.0, gamma_h=2.5, cutoff=10)
    assert boosted.std() > plain.std()


@pytest.mark.parametrize("kwargs", [{"gamma_l": -0.1}, {"gamma_h": -1},
                                    {"cutoff": 0}, {"cutoff": "x"},
                                    {"sharpness": 0}])
def test_invalid_params_raise(kwargs):
    with pytest.raises(ValueError):
        homomorphic_filter(make_test_image(), **kwargs)


@pytest.mark.parametrize("bad", [np.zeros((5,)), np.zeros((10, 10, 4)),
                                 np.full((10, 10), np.nan), -np.ones((10, 10)),
                                 "nope", None])
def test_invalid_images_raise(bad):
    with pytest.raises(ValueError):
        homomorphic_filter(bad)


def test_invalid_kernel_shape_raises():
    with pytest.raises(ValueError):
        homomorphic_kernel((0, 10))
    with pytest.raises(ValueError):
        homomorphic_kernel("32")
