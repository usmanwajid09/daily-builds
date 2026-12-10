import numpy as np
import pytest

from hu_moments.hu_moments import (
    centroid,
    central_moment,
    hu_distance,
    hu_moments,
    log_hu_moments,
    normalized_central_moment,
    raw_moment,
)
from hu_moments.demo import make_l_shape


def _rectangle(shape=(40, 50), rows=(10, 20), cols=(5, 25)):
    image = np.zeros(shape)
    image[rows[0]:rows[1], cols[0]:cols[1]] = 1.0
    return image


def test_raw_moment_00_is_area():
    assert raw_moment(_rectangle(), 0, 0) == pytest.approx(10 * 20)


def test_centroid_of_rectangle():
    x, y = centroid(_rectangle())
    assert x == pytest.approx((5 + 24) / 2)
    assert y == pytest.approx((10 + 19) / 2)


def test_centroid_single_pixel():
    image = np.zeros((10, 10))
    image[3, 7] = 2.0
    assert centroid(image) == pytest.approx((7.0, 3.0))


def test_central_moments_first_order_vanish():
    image = make_l_shape()
    assert central_moment(image, 1, 0) == pytest.approx(0, abs=1e-9)
    assert central_moment(image, 0, 1) == pytest.approx(0, abs=1e-9)


def test_central_moment_00_is_mass():
    image = make_l_shape()
    assert central_moment(image, 0, 0) == pytest.approx(image.sum())


def test_hu_moments_shape_and_finite():
    moments = hu_moments(make_l_shape())
    assert moments.shape == (7,)
    assert np.isfinite(moments).all()


def test_hu_translation_invariance():
    a = make_l_shape(offset=(2, 3))
    b = make_l_shape(offset=(20, 30))
    assert np.allclose(hu_moments(a), hu_moments(b), atol=1e-12)


def test_hu_scale_invariance_approx():
    a = make_l_shape(scale=1)
    b = make_l_shape(scale=2, offset=(10, 10))
    assert hu_distance(a, b) < 0.1


def test_hu_different_shapes_differ():
    assert hu_distance(make_l_shape(), _rectangle()) > 0.5


def test_hu_distance_to_self_zero():
    image = make_l_shape()
    assert hu_distance(image, image) == pytest.approx(0.0)


def test_log_hu_matches_definition():
    image = make_l_shape()
    moments = hu_moments(image)
    expected = np.array([
        0.0 if h == 0 else -np.sign(h) * np.log10(abs(h)) for h in moments])
    assert np.allclose(log_hu_moments(image), expected)


def test_normalized_moment_scale_invariance():
    a = _rectangle()
    b = _rectangle(shape=(80, 100), rows=(20, 40), cols=(10, 50))
    assert normalized_central_moment(a, 2, 0) == pytest.approx(
        normalized_central_moment(b, 2, 0), rel=0.05)


def test_symmetric_shape_odd_moments_small():
    # A centred rectangle is symmetric: third-order etas vanish, so
    # Hu moments 3-7 (built from them) are ~0.
    moments = hu_moments(_rectangle())
    assert np.allclose(moments[2:], 0, atol=1e-12)


@pytest.mark.parametrize("bad", [np.zeros((5, 5)), -np.ones((5, 5)),
                                 np.ones((5, 5, 3)), np.array([]),
                                 np.full((4, 4), np.nan)])
def test_invalid_images_rejected(bad):
    with pytest.raises(ValueError):
        hu_moments(bad)


def test_invalid_orders_rejected():
    image = _rectangle()
    with pytest.raises(ValueError):
        raw_moment(image, -1, 0)
    with pytest.raises(ValueError):
        raw_moment(image, 1.5, 0)
    with pytest.raises(ValueError):
        normalized_central_moment(image, 1, 0)
