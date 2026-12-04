"""Tests for morphological_reconstruction."""

import numpy as np
import pytest

from morphological_reconstruction import (
    fill_holes,
    geodesic_dilation,
    reconstruction_by_dilation,
    reconstruction_by_erosion,
    remove_border_objects,
)


def _disc(height=40, width=50, centre=(20, 25), radius=10):
    rows, cols = np.mgrid[0:height, 0:width]
    return (rows - centre[0]) ** 2 + (cols - centre[1]) ** 2 <= radius ** 2


def _ring(height=40, width=50, centre=(20, 25), outer=12, inner=5):
    return _disc(height, width, centre, outer) & \
        ~_disc(height, width, centre, inner)


def test_seed_inside_disc_recovers_whole_disc():
    mask = _disc()
    marker = np.zeros_like(mask)
    marker[20, 25] = True
    result, n_iterations = reconstruction_by_dilation(marker, mask)
    assert np.array_equal(result, mask)
    assert n_iterations > 0
    assert n_iterations <= max(mask.shape)


def test_marker_equal_to_mask_returns_immediately():
    mask = _disc()
    result, n_iterations = reconstruction_by_dilation(mask, mask)
    assert np.array_equal(result, mask)
    assert n_iterations == 0


def test_marker_outside_mask_raises():
    mask = _disc()
    marker = np.zeros_like(mask)
    marker[0, 0] = True  # outside the disc
    with pytest.raises(ValueError, match="subset"):
        reconstruction_by_dilation(marker, mask)
    with pytest.raises(ValueError, match="subset"):
        geodesic_dilation(marker, mask)


def test_fill_holes_fills_enclosed_hole_not_open_notch():
    ring = _ring()
    # A notch open to the border: cut a channel from the ring's hole
    # out through the disc edge and the image border.
    notched = ring.copy()
    notched[20, 25:50] = False  # channel from the hole to the right border
    filled_ring = fill_holes(ring)
    assert np.array_equal(filled_ring, _disc(radius=12))
    # The notch is open to the border, so it is background, not a hole.
    filled_notched = fill_holes(notched)
    assert not np.array_equal(filled_notched, _disc(radius=12))
    # The notch itself stays open (background) after filling.
    assert filled_notched[20, 25] == False
    assert filled_notched[20, 40] == False


def test_fill_holes_no_holes_unchanged():
    image = _disc()
    assert np.array_equal(fill_holes(image), image)
    assert np.array_equal(fill_holes(np.zeros((5, 5), dtype=bool)),
                          np.zeros((5, 5), dtype=bool))
    assert np.array_equal(fill_holes(np.ones((5, 5), dtype=bool)),
                          np.ones((5, 5), dtype=bool))


def test_fill_holes_grows_disc_by_exact_hole_size():
    ring = _ring()
    hole = _disc(radius=5)
    filled = fill_holes(ring)
    assert filled.sum() == ring.sum() + hole.sum()


def test_erosion_reconstruction_is_dual_of_dilation():
    mask = _disc()
    marker = np.ones_like(mask)  # superset marker: whole image ...
    marker[0, 0] = False  # ... except one False seed outside the disc
    eroded, n_iterations = reconstruction_by_erosion(marker, mask)
    # The False seed erodes everything outside the disc; the disc itself
    # is restored by the pointwise-max with the mask at every step.
    assert np.array_equal(eroded, mask)
    assert n_iterations > 0
    # Duality: R_erosion(m, M) == ~R_dilation(~m, ~M). The dual marker
    # (~m, a single seed at the corner) is a subset of the dual mask
    # (~M, everything outside the disc), so the dual call is valid.
    dilated_complement, _ = reconstruction_by_dilation(~marker, ~mask)
    assert np.array_equal(eroded, ~dilated_complement)


def test_erosion_marker_not_superset_raises():
    mask = _disc()
    marker = np.zeros_like(mask)  # smaller than mask
    with pytest.raises(ValueError, match="superset"):
        reconstruction_by_erosion(marker, mask)


def test_remove_border_objects_removes_only_border_touching():
    image = _disc()  # interior disc
    image[0:3, 0:3] = True  # speck touching the border
    image[39, 49] = True    # single border pixel
    cleaned = remove_border_objects(image)
    assert np.array_equal(cleaned, _disc())
    assert cleaned[0:3, 0:3].sum() == 0
    assert cleaned[39, 49] == False


def test_invalid_inputs_raise():
    mask = _disc()
    marker = np.zeros((10, 10), dtype=bool)
    with pytest.raises(ValueError, match="shape"):
        reconstruction_by_dilation(marker, mask)
    with pytest.raises(ValueError, match="2D"):
        reconstruction_by_dilation(np.zeros((5, 5, 5), dtype=bool), mask)
    with pytest.raises(ValueError, match="empty"):
        reconstruction_by_dilation(np.zeros((0, 0), dtype=bool),
                                   np.zeros((0, 0), dtype=bool))
    with pytest.raises(ValueError, match="connectivity"):
        reconstruction_by_dilation(mask, mask, connectivity=6)
    with pytest.raises(ValueError, match="connectivity"):
        geodesic_dilation(mask, mask, connectivity=3)
    with pytest.raises(ValueError, match="only 0 and 1"):
        fill_holes(np.array([[0, 2], [1, 0]]))
    with pytest.raises(ValueError, match="boolean"):
        fill_holes(np.array([[0.5, 0.0], [1.0, 0.0]]))


def test_empty_and_all_ones_edge_cases():
    empty = np.zeros((6, 8), dtype=bool)
    result, n = reconstruction_by_dilation(empty, empty)
    assert np.array_equal(result, empty)
    assert n == 0
    assert np.array_equal(fill_holes(empty), empty)
    assert np.array_equal(remove_border_objects(empty), empty)
    ones = np.ones((6, 8), dtype=bool)
    result, n = reconstruction_by_dilation(ones, ones)
    assert np.array_equal(result, ones)
    assert n == 0
    assert np.array_equal(fill_holes(ones), ones)
    assert np.array_equal(remove_border_objects(ones),
                          np.zeros((6, 8), dtype=bool))


def test_determinism_and_connectivity():
    mask = _disc()
    marker = np.zeros_like(mask)
    marker[20, 25] = True
    first, n1 = reconstruction_by_dilation(marker, mask)
    second, n2 = reconstruction_by_dilation(marker, mask)
    assert np.array_equal(first, second)
    assert n1 == n2
    # 8-connectivity reaches a diagonal-only shape; 4-connectivity cannot.
    diag = np.zeros((5, 5), dtype=bool)
    np.fill_diagonal(diag, True)
    seed = np.zeros((5, 5), dtype=bool)
    seed[0, 0] = True
    result4, _ = reconstruction_by_dilation(seed, diag, connectivity=4)
    result8, _ = reconstruction_by_dilation(seed, diag, connectivity=8)
    assert result4.sum() == 1
    assert np.array_equal(result8, diag)
    # Integer 0/1 input is accepted and treated as boolean.
    result, _ = reconstruction_by_dilation(marker.astype(np.int64),
                                           mask.astype(np.int64))
    assert np.array_equal(result, mask)
