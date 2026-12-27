import numpy as np
import pytest
from morphological_tophat.morphological_tophat import (
    blackhat, closing, dilate, erode, make_structuring_element, opening, white_tophat)

def test_constant_invariant():
    img = np.full((9, 9), 0.4)
    for f in (erode, dilate, opening, closing):
        assert np.allclose(f(img, 5), 0.4)
    assert np.allclose(white_tophat(img, 5), 0)
    assert np.allclose(blackhat(img, 5), 0)

def test_erode_shrinks_bright():
    img = np.zeros((7, 7)); img[2:5, 2:5] = 1
    out = erode(img, 3)
    assert out[3, 3] == 1 and out.sum() == 1

def test_dilate_grows_bright():
    img = np.zeros((7, 7)); img[3, 3] = 1
    assert dilate(img, 3).sum() == 9

def test_opening_removes_small_bright():
    img = np.full((15, 15), 0.2); img[7, 7] = 1
    assert opening(img, 5).max() == pytest.approx(0.2)

def test_closing_removes_small_dark():
    img = np.full((15, 15), 0.8); img[7, 7] = 0
    assert closing(img, 5).min() == pytest.approx(0.8)

def test_white_tophat_finds_bright_spot():
    img = np.full((21, 21), 0.3); img[9:12, 9:12] = 0.9
    th = white_tophat(img, 7)
    assert th[10, 10] == pytest.approx(0.6) and th[0, 0] == pytest.approx(0)

def test_blackhat_finds_dark_spot():
    img = np.full((21, 21), 0.7); img[9:12, 9:12] = 0.1
    bh = blackhat(img, 7)
    assert bh[10, 10] == pytest.approx(0.6) and bh[0, 0] == pytest.approx(0)

def test_se_shapes():
    assert make_structuring_element(3, "cross").sum() == 5
    assert make_structuring_element(3, "square").sum() == 9
    assert make_structuring_element(5, "disk")[0, 0] == False

def test_uint8_input():
    img = np.full((5, 5), 128, dtype=np.uint8)
    assert erode(img, 3)[0, 0] == pytest.approx(128 / 255)

def test_custom_se():
    img = np.zeros((5, 5)); img[2, 2] = 1
    se = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    assert dilate(img, se).sum() == 5

def test_range_preserved():
    rng = np.random.default_rng(1); img = rng.random((20, 20))
    for f in (erode, dilate, opening, closing, white_tophat, blackhat):
        out = f(img, 5); assert out.min() >= 0 and out.max() <= 1

def test_invalid_image():
    with pytest.raises(ValueError): erode(np.zeros((3, 3, 3)), 3)
    with pytest.raises(ValueError): erode(np.full((3, 3), 2.0), 3)

def test_invalid_se():
    with pytest.raises(ValueError): make_structuring_element(4)
    with pytest.raises(ValueError): make_structuring_element(3, "star")
    with pytest.raises(ValueError): erode(np.zeros((5, 5)), np.zeros((3, 3), bool))
