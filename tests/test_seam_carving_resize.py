import numpy as np
import pytest
from seam_carving_resize.seam_carving_resize import (
    cumulative_energy, energy_map, find_vertical_seam, mark_seam,
    remove_vertical_seam, resize_width)

def _scene():
    img = np.tile(np.linspace(0.2, 0.4, 60), (40, 1))
    yy, xx = np.mgrid[0:40, 0:60]
    img[(yy - 20) ** 2 + (xx - 30) ** 2 <= 10 ** 2] = 0.95
    return img

def test_energy_flat_is_zero():
    assert np.allclose(energy_map(np.full((8, 8), 0.5)), 0)

def test_energy_high_at_edge():
    img = np.zeros((10, 10)); img[:, 5:] = 1
    e = energy_map(img)
    assert e[:, 4:6].max() > e[:, 0].max()

def test_seam_shape_and_steps():
    seam = find_vertical_seam(energy_map(_scene()))
    assert seam.shape == (40,)
    assert np.all(np.abs(np.diff(seam)) <= 1)

def test_seam_avoids_object():
    seam = find_vertical_seam(energy_map(_scene()))
    # disk spans cols 20-40; a min-energy seam should stay in the background
    assert np.all((seam < 18) | (seam > 42))

def test_cumulative_first_row():
    e = np.random.default_rng(0).random((5, 6))
    assert np.allclose(cumulative_energy(e)[0], e[0])

def test_remove_seam_shrinks():
    img = np.random.default_rng(1).random((10, 12))
    out = remove_vertical_seam(img, np.zeros(10, int))
    assert out.shape == (10, 11)
    assert np.allclose(out, img[:, 1:])

def test_remove_seam_colour():
    img = np.random.default_rng(2).random((8, 9, 3))
    assert remove_vertical_seam(img, np.full(8, 4)).shape == (8, 8, 3)

def test_resize_width():
    out = resize_width(_scene(), 40)
    assert out.shape == (40, 40)

def test_resize_preserves_object_pixels():
    img = _scene()
    out = resize_width(img, 44)
    assert (out > 0.9).sum() >= 0.95 * (img > 0.9).sum()

def test_resize_same_width_noop():
    img = _scene()
    assert np.allclose(resize_width(img, 60), img)

def test_resize_invalid_target():
    img = _scene()
    with pytest.raises(ValueError): resize_width(img, 61)
    with pytest.raises(ValueError): resize_width(img, 0)

def test_invalid_seam():
    img = _scene()
    with pytest.raises(ValueError): remove_vertical_seam(img, np.zeros(5, int))
    with pytest.raises(ValueError): remove_vertical_seam(img, np.full(40, 99))

def test_invalid_image():
    with pytest.raises(ValueError): energy_map(np.full((5, 5), 2.0))
    with pytest.raises(ValueError): cumulative_energy(-np.ones((3, 3)))

def test_mark_seam():
    img = np.zeros((6, 6))
    marked = mark_seam(img, np.arange(6))
    assert np.all(np.diag(marked) == 1) and marked.sum() == 6
