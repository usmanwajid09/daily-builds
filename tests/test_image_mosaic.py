"""Tests for image_mosaic (photomosaic builder)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from image_mosaic import (
    build_mosaic,
    generate_tile_library,
    mosaic_error,
    tile_mean_colours,
)


def make_target(size=128, seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)


def test_mosaic_shape_equals_target_shape():
    target = make_target(128)
    mosaic, _ = build_mosaic(target, generate_tile_library(64, 16), 16)
    assert mosaic.shape == target.shape


def test_mosaic_crops_target_to_tile_multiple():
    target = make_target(130)
    mosaic, indices = build_mosaic(target, generate_tile_library(64, 16), 16)
    assert mosaic.shape == (128, 128, 3)
    assert indices.shape == (8, 8)


def test_tile_indices_shape():
    target = make_target(96)
    _, indices = build_mosaic(target, generate_tile_library(64, 16), 16)
    assert indices.shape == (6, 6)
    assert indices.min() >= 0
    assert indices.max() < 64


def test_mosaic_error_below_threshold_on_simple_target():
    yy, xx = np.mgrid[0:128, 0:128]
    target = np.zeros((128, 128, 3), dtype=np.uint8)
    target[:, :, 0] = (xx * 255 // 127).astype(np.uint8)
    target[:, :, 1] = (yy * 255 // 127).astype(np.uint8)
    target[:, :, 2] = 128
    mosaic, _ = build_mosaic(target, generate_tile_library(64, 16), 16)
    assert mosaic_error(target, mosaic) < 40


def test_more_tiles_error_not_worse_than_fewer_tiles():
    target = make_target(64, seed=3)
    few, _ = build_mosaic(target, generate_tile_library(8, 16), 16)
    many, _ = build_mosaic(target, generate_tile_library(64, 16), 16)
    assert mosaic_error(target, many) <= mosaic_error(target, few)


def test_single_solid_tile_reproduces_its_colour():
    colour = np.array([10, 200, 90], dtype=np.uint8)
    tile = np.broadcast_to(colour, (16, 16, 3)).copy()
    target = make_target(64)
    mosaic, indices = build_mosaic(target, [tile], 16)
    assert np.all(mosaic == colour)
    assert np.all(indices == 0)
    assert mosaic_error(target, mosaic) > 0  # target is not that colour


def test_invalid_2d_target_raises():
    with pytest.raises(ValueError):
        build_mosaic(np.zeros((64, 64), dtype=np.uint8),
                     generate_tile_library(4, 16), 16)


def test_empty_tiles_raises():
    with pytest.raises(ValueError):
        build_mosaic(make_target(64), [], 16)


def test_zero_tile_size_raises():
    with pytest.raises(ValueError):
        build_mosaic(make_target(64), generate_tile_library(4, 16), 0)


def test_mismatched_tile_sizes_raise():
    tiles = generate_tile_library(4, 16)
    tiles.append(np.zeros((8, 8, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        build_mosaic(make_target(64), tiles, 16)


def test_generate_tile_library_count_and_shape():
    tiles = generate_tile_library(n_tiles=32, tile_size=8, seed=7)
    assert len(tiles) == 32
    for tile in tiles:
        assert tile.shape == (8, 8, 3)
        assert tile.dtype == np.uint8


def test_distinct_tiles_used_greater_than_one_on_varied_target():
    # Four quadrants in different colours: each cell's mean colour is
    # genuinely different, so several tiles must be chosen. (A random
    # per-pixel target would NOT work here: each 16x16 cell mean would
    # average out to mid-grey and correctly pick a single tile.)
    target = np.zeros((128, 128, 3), dtype=np.uint8)
    target[:64, :64] = (220, 30, 30)      # red
    target[:64, 64:] = (30, 220, 30)      # green
    target[64:, :64] = (30, 30, 220)      # blue
    target[64:, 64:] = (230, 220, 30)     # yellow
    _, indices = build_mosaic(target, generate_tile_library(64, 16), 16)
    assert len(np.unique(indices)) > 1


def test_tile_mean_colours_shape_and_values():
    tiles = generate_tile_library(4, 16)
    means = tile_mean_colours(tiles)
    assert means.shape == (4, 3)
    assert np.allclose(means[0], [0, 0, 0])  # first tile: solid black
