import numpy as np
import pytest

from brief_descriptor.brief import (
    compute_brief,
    filter_valid_keypoints,
    generate_sampling_pattern,
    hamming_distance,
    match_descriptors,
    pack_descriptors,
)
from brief_descriptor.demo import KEYPOINTS, SHIFT, make_test_images


def _texture(shape=(80, 90), seed=5):
    rng = np.random.default_rng(seed)
    image = rng.random(shape)
    return (image + np.roll(image, 1, 0) + np.roll(image, 1, 1)) / 3.0


def test_pattern_shape_and_bounds():
    pattern = generate_sampling_pattern(n_bits=128, patch_size=31, seed=0)
    assert pattern.shape == (128, 2, 2)
    assert np.abs(pattern).max() <= 15


def test_pattern_deterministic_per_seed():
    a = generate_sampling_pattern(64, 31, seed=42)
    b = generate_sampling_pattern(64, 31, seed=42)
    c = generate_sampling_pattern(64, 31, seed=43)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_descriptor_shape_and_binary():
    desc = compute_brief(_texture(), [(30, 30), (40, 50)])
    assert desc.shape == (2, 256)
    assert desc.dtype == np.uint8
    assert set(np.unique(desc)) <= {0, 1}


def test_same_keypoint_same_descriptor():
    image = _texture()
    desc = compute_brief(image, [(30, 30), (30, 30)])
    assert hamming_distance(desc[0], desc[1]) == 0


def test_inverted_image_flips_bits():
    image = _texture()
    desc = compute_brief(image, [(40, 45)], smooth_sigma=0)
    inverted = compute_brief(1.0 - image, [(40, 45)], smooth_sigma=0)
    # Every strict comparison flips; exact ties are measure-zero here.
    assert hamming_distance(desc[0], inverted[0]) >= 250


def test_brightness_offset_invariance():
    image = 0.2 + 0.5 * _texture()  # headroom so +0.1 does not clip
    desc = compute_brief(image, [(40, 45)])
    shifted = compute_brief(image + 0.1, [(40, 45)])
    assert hamming_distance(desc[0], shifted[0]) == 0


def test_uint8_matches_float():
    image = _texture()
    desc_f = compute_brief(image, [(40, 45)])
    desc_u = compute_brief((image * 255).astype(np.uint8), [(40, 45)])
    # Quantisation can flip near-tie comparisons, but only a few.
    assert hamming_distance(desc_f[0], desc_u[0]) <= 10


def test_shifted_image_matches_demo_keypoints():
    image1, image2 = make_test_images()
    kps1 = np.array(KEYPOINTS)
    kps2 = kps1 + np.array(SHIFT)
    matches = match_descriptors(compute_brief(image1, kps1),
                                compute_brief(image2, kps2))
    assert len(matches) == len(KEYPOINTS)
    assert all(i == j and d == 0 for i, j, d in matches)


def test_filter_valid_keypoints():
    kps = [(0, 0), (20, 20), (79, 89), (40, 45)]
    valid, mask = filter_valid_keypoints((80, 90), kps, patch_size=31)
    assert mask.tolist() == [False, True, False, True]
    assert valid.tolist() == [[20, 20], [40, 45]]


def test_border_keypoint_raises():
    with pytest.raises(ValueError):
        compute_brief(_texture(), [(5, 40)])


def test_empty_keypoints_gives_empty_descriptors():
    desc = compute_brief(_texture(), np.empty((0, 2), dtype=int))
    assert desc.shape == (0, 256)


def test_custom_pattern_bit_count():
    pattern = generate_sampling_pattern(n_bits=64, patch_size=15, seed=1)
    desc = compute_brief(_texture(), [(40, 45)], pattern=pattern, patch_size=15)
    assert desc.shape == (1, 64)


def test_hamming_distance_known_values():
    assert hamming_distance([0, 1, 1, 0], [0, 0, 1, 1]) == 2
    assert hamming_distance([1, 1], [1, 1]) == 0
    with pytest.raises(ValueError):
        hamming_distance([0, 1], [0, 1, 0])
    with pytest.raises(ValueError):
        hamming_distance([0, 2], [0, 1])


def test_match_max_distance_and_cross_check():
    desc1 = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.uint8)
    desc2 = np.array([[0, 0, 0, 1], [1, 1, 0, 0]], dtype=np.uint8)
    matches = match_descriptors(desc1, desc2)
    assert matches[0] == (0, 0, 1)
    assert match_descriptors(desc1, desc2, max_distance=0) == []
    assert match_descriptors(desc1[:0], desc2) == []


def test_pack_descriptors():
    desc = np.array([[1, 0, 1, 0, 0, 0, 0, 0, 1]], dtype=np.uint8)
    packed = pack_descriptors(desc)
    assert packed.shape == (1, 2)
    assert packed[0, 0] == 0b10100000
    assert packed[0, 1] == 0b10000000


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        generate_sampling_pattern(n_bits=0)
    with pytest.raises(ValueError):
        generate_sampling_pattern(patch_size=30)  # even
    with pytest.raises(ValueError):
        compute_brief(np.zeros((50, 50, 3)), [(25, 25)])
    with pytest.raises(ValueError):
        compute_brief(_texture(), [(40.5, 45)])
    with pytest.raises(ValueError):
        match_descriptors(np.zeros((2, 8), dtype=np.uint8),
                          np.zeros((2, 16), dtype=np.uint8))
    with pytest.raises(ValueError):
        compute_brief(_texture(), [(40, 45)],
                      pattern=np.zeros((4, 2, 2), dtype=int) + 99)
