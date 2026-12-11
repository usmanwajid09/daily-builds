import numpy as np
import pytest

from elastic_deformation_augment.elastic_deformation_augment import (
    bilinear_sample,
    displacement_fields,
    elastic_deform,
)
from elastic_deformation_augment.demo import make_digit


def test_alpha_zero_is_identity():
    image = make_digit()
    assert elastic_deform(image, alpha=0.0, seed=0) == pytest.approx(image)


def test_zero_displacement_is_identity():
    image = make_digit()
    zeros = np.zeros(image.shape)
    assert elastic_deform(image, displacement=(zeros, zeros)) == \
        pytest.approx(image)


def test_constant_image_unchanged_by_any_warp():
    image = np.full((32, 32), 0.7)
    warped = elastic_deform(image, alpha=8.0, sigma=3.0, seed=1)
    assert warped == pytest.approx(image)


def test_shape_preserved_gray_and_colour():
    gray = make_digit()
    colour = np.stack([gray, gray * 0.5, gray * 0.25], axis=2)
    assert elastic_deform(gray, alpha=5, sigma=4, seed=0).shape == gray.shape
    assert elastic_deform(colour, alpha=5, sigma=4, seed=0).shape == \
        colour.shape


def test_warp_actually_changes_image_but_keeps_ink():
    image = make_digit()
    warped = elastic_deform(image, alpha=6.0, sigma=5.0, seed=0)
    assert np.abs(warped - image).mean() > 0.005
    ink_before = (image > 0.5).sum()
    ink_after = (warped > 0.5).sum()
    assert 0.6 * ink_before < ink_after < 1.6 * ink_before


def test_deterministic_with_seed():
    image = make_digit()
    a = elastic_deform(image, alpha=6, sigma=5, seed=3)
    b = elastic_deform(image, alpha=6, sigma=5, seed=3)
    c = elastic_deform(image, alpha=6, sigma=5, seed=4)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_displacement_max_is_alpha():
    dx, dy = displacement_fields((48, 48), alpha=7.0, sigma=4.0, seed=0)
    assert max(np.abs(dx).max(), np.abs(dy).max()) == pytest.approx(7.0)


def test_displacement_field_is_smooth():
    dx, _ = displacement_fields((64, 64), alpha=10.0, sigma=6.0, seed=0)
    neighbour_step = np.abs(np.diff(dx, axis=1)).max()
    assert neighbour_step < 2.0  # no jumps: coherent warp, not noise


def test_larger_sigma_gives_smoother_field():
    rough, _ = displacement_fields((64, 64), alpha=10.0, sigma=1.0, seed=0)
    smooth, _ = displacement_fields((64, 64), alpha=10.0, sigma=8.0, seed=0)
    assert np.abs(np.diff(smooth, axis=1)).mean() < \
        np.abs(np.diff(rough, axis=1)).mean()


def test_constant_displacement_shifts_image():
    image = np.zeros((16, 16))
    image[8, 8] = 1.0
    dx = np.full(image.shape, 2.0)  # sample 2px right => content moves left
    dy = np.zeros(image.shape)
    warped = elastic_deform(image, displacement=(dx, dy))
    assert warped[8, 6] == pytest.approx(1.0)
    assert warped[8, 8] == pytest.approx(0.0)


def test_bilinear_sample_halfway_between_pixels():
    image = np.array([[0.0, 10.0], [20.0, 30.0]])
    assert bilinear_sample(image, np.array([0.5]), np.array([0.5])) == \
        pytest.approx([15.0])


def test_bilinear_sample_clamps_to_edge():
    image = np.array([[0.0, 10.0], [20.0, 30.0]])
    assert bilinear_sample(image, np.array([-5.0]), np.array([99.0])) == \
        pytest.approx([20.0])


@pytest.mark.parametrize("kwargs", [{"alpha": -1.0}, {"sigma": 0.0},
                                    {"sigma": -2.0}])
def test_invalid_alpha_sigma_rejected(kwargs):
    with pytest.raises(ValueError):
        elastic_deform(make_digit(), **kwargs)


def test_invalid_image_rejected():
    with pytest.raises(ValueError):
        elastic_deform(np.zeros((4, 4, 3, 2)))
    with pytest.raises(ValueError):
        elastic_deform(np.full((16, 16), np.nan))


def test_wrong_displacement_shape_rejected():
    image = make_digit()
    with pytest.raises(ValueError):
        elastic_deform(image, displacement=(np.zeros((8, 8)),
                                            np.zeros((8, 8))))
