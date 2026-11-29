"""Tests for chamfer_matching."""
import numpy as np
import pytest

from chamfer_matching.matching import (
    chamfer_distance,
    distance_transform,
    find_best_match,
)


def rectangle_outline(rows, cols):
    outline = np.zeros((rows, cols), dtype=bool)
    outline[0, :] = True
    outline[-1, :] = True
    outline[:, 0] = True
    outline[:, -1] = True
    return outline


def make_edge_map():
    edges = np.zeros((60, 80), dtype=bool)
    edges[10:30, 20:50] = rectangle_outline(20, 30)
    return edges


def test_edge_pixels_have_zero_distance():
    dist = distance_transform(make_edge_map())
    assert dist[10, 20] == 0.0
    assert dist[29, 49] == 0.0


def test_orthogonal_neighbour_distance_is_one():
    edges = np.zeros((11, 11), dtype=bool)
    edges[5, 5] = True
    dist = distance_transform(edges)
    assert dist[5, 6] == pytest.approx(1.0)
    assert dist[4, 5] == pytest.approx(1.0)


def test_diagonal_neighbour_distance_is_sqrt2():
    edges = np.zeros((11, 11), dtype=bool)
    edges[5, 5] = True
    dist = distance_transform(edges)
    assert dist[6, 6] == pytest.approx(np.sqrt(2.0))


def test_distance_grows_with_distance_from_edge():
    edges = np.zeros((21, 21), dtype=bool)
    edges[10, 10] = True
    dist = distance_transform(edges)
    assert dist[10, 12] < dist[10, 15] < dist[10, 19]


def test_no_edges_raises():
    with pytest.raises(ValueError):
        distance_transform(np.zeros((10, 10), dtype=bool))


def test_1d_edge_map_raises():
    with pytest.raises(ValueError):
        distance_transform(np.zeros(10, dtype=bool))


def test_perfect_match_scores_zero():
    edges = make_edge_map()
    dist = distance_transform(edges)
    assert chamfer_distance(dist, rectangle_outline(20, 30), 10, 20) == 0.0


def test_wrong_placement_scores_positive():
    edges = make_edge_map()
    dist = distance_transform(edges)
    assert chamfer_distance(dist, rectangle_outline(20, 30), 0, 0) > 5.0


def test_chamfer_out_of_bounds_raises():
    dist = distance_transform(make_edge_map())
    with pytest.raises(ValueError):
        chamfer_distance(dist, rectangle_outline(20, 30), 50, 60)


def test_chamfer_empty_template_raises():
    dist = distance_transform(make_edge_map())
    with pytest.raises(ValueError):
        chamfer_distance(dist, np.zeros((5, 5), dtype=bool), 0, 0)


def test_find_best_match_locates_rectangle():
    top, left, score, _ = find_best_match(
        make_edge_map(), rectangle_outline(20, 30)
    )
    assert (top, left) == (10, 20)
    assert score == 0.0


def test_find_best_match_score_map_shape():
    _, _, _, score_map = find_best_match(
        make_edge_map(), rectangle_outline(20, 30)
    )
    assert score_map.shape == (41, 51)


def test_find_best_match_prefers_true_location_over_shifted():
    edges = make_edge_map()
    _, _, score, score_map = find_best_match(edges, rectangle_outline(20, 30))
    assert score < score_map[11, 21]  # one pixel off is worse


def test_template_larger_than_image_raises():
    with pytest.raises(ValueError):
        find_best_match(np.zeros((10, 10), dtype=bool), np.ones((20, 20), dtype=bool))


def test_single_pixel_template():
    edges = np.zeros((15, 15), dtype=bool)
    edges[7, 7] = True
    top, left, score, _ = find_best_match(edges, np.ones((1, 1), dtype=bool))
    assert (top, left) == (7, 7)
    assert score == 0.0
