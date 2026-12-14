"""Tests for patchmatch_search (small images for speed)."""

import numpy as np
import pytest

from patchmatch_search import (
    mean_patch_distance,
    patch_distance,
    patchmatch,
    random_nnf,
    reconstruct,
)
from patchmatch_search.demo import make_demo_data


def test_nnf_shape_and_bounds():
    source, target = make_demo_data()
    nnf = patchmatch(source, target, patch_size=5, iterations=3, seed=0)
    assert nnf.shape == (20, 20, 2)
    assert nnf[:, :, 0].min() >= 0 and nnf[:, :, 0].max() <= 25
    assert nnf[:, :, 1].min() >= 0 and nnf[:, :, 1].max() <= 25


def test_finds_exact_matches_for_shifted_crop():
    source, target = make_demo_data()
    nnf = patchmatch(source, target, patch_size=5, iterations=5, seed=0)
    assert mean_patch_distance(source, target, nnf, 5) < 1e-9


def test_beats_random_initialisation():
    rng = np.random.default_rng(3)
    source, target = rng.random((20, 20)), rng.random((24, 24))
    initial = random_nnf(source.shape, target.shape, 5, seed=0)
    nnf = patchmatch(source, target, patch_size=5, iterations=5, seed=0)
    # Unrelated random images have no exact matches, but PatchMatch
    # still finds much better-than-random patches (~0.53x here).
    assert (mean_patch_distance(source, target, nnf, 5)
            < 0.65 * mean_patch_distance(source, target, initial, 5))


def test_identical_images_match_exactly():
    image = np.random.default_rng(1).random((18, 18))
    nnf = patchmatch(image, image, patch_size=5, iterations=5, seed=0)
    assert mean_patch_distance(image, image, nnf, 5) < 1e-9


def test_more_iterations_never_worse():
    rng = np.random.default_rng(4)
    source, target = rng.random((18, 18)), rng.random((22, 22))
    one = patchmatch(source, target, patch_size=5, iterations=1, seed=0)
    five = patchmatch(source, target, patch_size=5, iterations=5, seed=0)
    assert (mean_patch_distance(source, target, five, 5)
            <= mean_patch_distance(source, target, one, 5) + 1e-12)


def test_deterministic_for_seed():
    source, target = make_demo_data()
    a = patchmatch(source, target, patch_size=5, iterations=3, seed=7)
    b = patchmatch(source, target, patch_size=5, iterations=3, seed=7)
    assert np.array_equal(a, b)


def test_reconstruct_recovers_source():
    source, target = make_demo_data()
    nnf = patchmatch(source, target, patch_size=5, iterations=5, seed=0)
    rebuilt = reconstruct(target, nnf, 5, source.shape)
    assert rebuilt.shape == source.shape
    assert np.mean((rebuilt - source) ** 2) < 1e-9


def test_flat_images_zero_distance():
    source = np.full((12, 12), 0.4)
    target = np.full((15, 15), 0.4)
    nnf = patchmatch(source, target, patch_size=4, iterations=2, seed=0)
    assert mean_patch_distance(source, target, nnf, 4) == 0.0
    assert np.allclose(reconstruct(target, nnf, 4, source.shape), 0.4)


def test_rgb_supported():
    rng = np.random.default_rng(5)
    canvas = rng.random((20, 20, 3))
    source = canvas[2:16, 3:17].copy()
    nnf = patchmatch(source, canvas, patch_size=4, iterations=4, seed=0)
    assert nnf.shape == (11, 11, 2)
    assert mean_patch_distance(source, canvas, nnf, 4) < 1e-9
    assert reconstruct(canvas, nnf, 4, source.shape).shape == source.shape


def test_patch_distance_values():
    a = np.zeros((3, 3))
    b = np.full((3, 3), 0.5)
    assert patch_distance(a, a) == 0.0
    assert patch_distance(a, b) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        patch_distance(a, np.zeros((2, 2)))


def test_mean_patch_distance_validation():
    source, target = make_demo_data()
    with pytest.raises(ValueError):
        mean_patch_distance(source, target, np.zeros((3, 3, 2), dtype=int), 5)
    bad = random_nnf(source.shape, target.shape, 5, seed=0)
    bad[0, 0] = (99, 0)
    with pytest.raises(ValueError):
        mean_patch_distance(source, target, bad, 5)


def test_invalid_patch_size():
    source, target = make_demo_data()
    for patch_size in [0, -1, 25, 2.5, "5", True]:
        with pytest.raises(ValueError):
            patchmatch(source, target, patch_size=patch_size)


def test_invalid_iterations():
    source, target = make_demo_data()
    for iterations in [0, -1, 1.5, "3"]:
        with pytest.raises(ValueError):
            patchmatch(source, target, iterations=iterations)


def test_invalid_images():
    target = np.zeros((20, 20))
    for source in [np.zeros((10,)), np.zeros((10, 10, 3)),
                   np.full((10, 10), 1.5), np.full((10, 10), np.nan)]:
        with pytest.raises(ValueError):
            patchmatch(source, target, patch_size=5)
