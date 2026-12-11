import numpy as np
import pytest

from retinex_msr.retinex_msr import (
    colour_restoration_factor,
    gaussian_blur,
    msrcr,
    multi_scale_retinex,
    normalize_to_uint8_range,
    single_scale_retinex,
)
from retinex_msr.demo import make_shaded_image


def test_gaussian_blur_constant_image_unchanged():
    image = np.full((20, 20, 3), 77.0)
    assert gaussian_blur(image, 3.0) == pytest.approx(image)


def test_gaussian_blur_preserves_mean_roughly():
    rng = np.random.default_rng(0)
    image = rng.uniform(0, 255, (40, 40))
    assert gaussian_blur(image, 2.0).mean() == pytest.approx(
        image.mean(), rel=0.05)


def test_ssr_of_constant_image_is_zero():
    assert single_scale_retinex(np.full((20, 20), 100.0), 5.0) == \
        pytest.approx(np.zeros((20, 20)), abs=1e-9)


def test_msr_of_constant_colour_image_is_zero():
    image = np.zeros((20, 20, 3))
    image[:] = [200.0, 100.0, 50.0]
    assert multi_scale_retinex(image, sigmas=(3.0, 9.0)) == \
        pytest.approx(np.zeros_like(image), abs=1e-9)


def test_msr_single_sigma_equals_ssr():
    rng = np.random.default_rng(0)
    image = rng.uniform(0, 255, (30, 30))
    assert multi_scale_retinex(image, sigmas=(4.0,)) == pytest.approx(
        single_scale_retinex(image, 4.0))


def test_msr_weights_are_normalised():
    rng = np.random.default_rng(0)
    image = rng.uniform(0, 255, (30, 30))
    a = multi_scale_retinex(image, sigmas=(2.0, 8.0), weights=(1.0, 1.0))
    b = multi_scale_retinex(image, sigmas=(2.0, 8.0), weights=(3.0, 3.0))
    assert a == pytest.approx(b)


def test_msrcr_output_range_and_shape():
    enhanced = msrcr(make_shaded_image(), sigmas=(3.0, 10.0, 30.0))
    assert enhanced.shape == (96, 96, 3)
    assert enhanced.min() >= 0.0 and enhanced.max() <= 255.0


def test_msrcr_reduces_illumination_gradient():
    image = make_shaded_image()
    enhanced = msrcr(image, sigmas=(3.0, 10.0, 30.0))
    ratio_before = image[24, 44].mean() / image[24, 4].mean()
    ratio_after = enhanced[24, 44].mean() / enhanced[24, 4].mean()
    assert ratio_before > 2.5
    assert ratio_after < ratio_before / 2.0  # same block, much more even


def test_msrcr_constant_image_is_mid_gray():
    image = np.full((24, 24, 3), 120.0)
    assert msrcr(image, sigmas=(3.0, 9.0)) == pytest.approx(
        np.full_like(image, 127.5))


def test_colour_restoration_favours_dominant_channel():
    image = np.zeros((10, 10, 3))
    image[:] = [200.0, 50.0, 50.0]
    factor = colour_restoration_factor(image)
    assert factor[0, 0, 0] > factor[0, 0, 1]
    assert factor[0, 0, 1] == pytest.approx(factor[0, 0, 2])


def test_normalize_stretches_to_full_range():
    image = np.linspace(10, 20, 100).reshape(10, 10)
    result = normalize_to_uint8_range(image, 0, 100)
    assert result.min() == pytest.approx(0.0)
    assert result.max() == pytest.approx(255.0)


@pytest.mark.parametrize("bad", [np.zeros((2, 2, 3)), np.zeros((10, 10, 4)),
                                 np.full((10, 10, 3), -1.0),
                                 np.full((10, 10, 3), np.nan)])
def test_invalid_image_rejected(bad):
    with pytest.raises(ValueError):
        msrcr(bad)


def test_invalid_sigmas_and_weights_rejected():
    image = make_shaded_image()
    with pytest.raises(ValueError):
        multi_scale_retinex(image, sigmas=())
    with pytest.raises(ValueError):
        multi_scale_retinex(image, sigmas=(-5.0,))
    with pytest.raises(ValueError):
        multi_scale_retinex(image, sigmas=(5.0, 10.0), weights=(1.0,))


def test_msrcr_requires_colour():
    with pytest.raises(ValueError):
        msrcr(np.zeros((20, 20)))


def test_invalid_alpha_beta_gain_rejected():
    image = make_shaded_image()
    with pytest.raises(ValueError):
        colour_restoration_factor(image, alpha=0)
    with pytest.raises(ValueError):
        msrcr(image, gain=-1.0)
