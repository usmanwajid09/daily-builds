import numpy as np
import pytest
from flood_fill_region.flood_fill_region import flood_fill, flood_fill_region, region_stats

def test_uniform_image_fills_all():
    assert flood_fill(np.full((10, 12), 0.5), (0, 0), 0.0).all()

def test_block_region():
    img = np.zeros((10, 10)); img[2:6, 3:7] = 0.8
    mask = flood_fill(img, (3, 4), 0.1)
    assert mask.sum() == 16 and not mask[0, 0]

def test_tolerance_boundary():
    img = np.array([[0.5, 0.59, 0.61]])
    assert flood_fill(img, (0, 0), 0.1).sum() == 2

def test_diagonal_needs_8_connectivity():
    img = np.zeros((3, 3)); img[0, 0] = img[1, 1] = img[2, 2] = 0.9
    assert flood_fill(img, (0, 0), 0.1, connectivity=4).sum() == 1
    assert flood_fill(img, (0, 0), 0.1, connectivity=8).sum() == 3

def test_colour_image():
    img = np.zeros((8, 8, 3)); img[:, :4] = [1, 0, 0]; img[:, 4:] = [0, 0, 1]
    mask = flood_fill(img, (4, 1), 0.1)
    assert mask.sum() == 32 and not mask[:, 4:].any()

def test_region_stats():
    img = np.zeros((10, 10)); img[2:6, 3:7] = 0.8
    s = region_stats(img, flood_fill(img, (3, 4), 0.1))
    assert s["area"] == 16 and s["mean_color"] == pytest.approx(0.8)
    assert s["bbox"] == (2, 3, 5, 6)

def test_flood_fill_region_dict():
    img = np.zeros((6, 6, 3)); img[1:4, 1:4] = [0.2, 0.4, 0.6]
    r = flood_fill_region(img, (2, 2), 0.05)
    assert r["area"] == 9
    assert r["mean_color"] == pytest.approx((0.2, 0.4, 0.6))

def test_seed_out_of_bounds():
    with pytest.raises(ValueError): flood_fill(np.zeros((4, 4)), (4, 0))
    with pytest.raises(ValueError): flood_fill(np.zeros((4, 4)), (0, -1))

def test_invalid_args():
    img = np.zeros((4, 4))
    with pytest.raises(ValueError): flood_fill(img, (0, 0), tolerance=-0.1)
    with pytest.raises(ValueError): flood_fill(img, (0, 0), connectivity=6)
    with pytest.raises(ValueError): flood_fill(np.full((4, 4), 1.5), (0, 0))

def test_uint8():
    img = np.zeros((6, 6), np.uint8); img[2:4, 2:4] = 200
    assert flood_fill(img, (2, 2), 0.1).sum() == 4

def test_barrier_blocks_growth():
    img = np.full((5, 9), 0.5); img[:, 4] = 0.0
    mask = flood_fill(img, (2, 1), 0.1)
    assert mask.sum() == 20 and not mask[:, 5:].any()

def test_empty_mask_stats():
    with pytest.raises(ValueError):
        region_stats(np.zeros((4, 4)), np.zeros((4, 4), bool))

def test_mask_shape_mismatch():
    with pytest.raises(ValueError):
        region_stats(np.zeros((4, 4)), np.zeros((3, 4), bool))
