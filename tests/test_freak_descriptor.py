import numpy as np
import pytest

from freak_descriptor.freak_descriptor import (
    comparison_pairs,
    freak_descriptor,
    hamming_distance,
    match_descriptors,
    pack_descriptor,
    retinal_sampling_pattern,
    sample_retina,
)
from freak_descriptor.demo import make_patch


def test_pattern_points_within_unit_disc():
    points, radii = retinal_sampling_pattern()
    assert points.shape[1] == 2 and len(points) == len(radii)
    assert np.all(np.linalg.norm(points, axis=1) <= 1.0 + 1e-9)
    assert points[0] == pytest.approx([0.0, 0.0])  # centre point first


def test_descriptor_shape_and_values():
    desc = freak_descriptor(make_patch(), descriptor_bits=128)
    assert desc.shape == (128,)
    assert set(np.unique(desc)) <= {0, 1}


def test_identical_patch_distance_zero():
    patch = make_patch()
    assert hamming_distance(freak_descriptor(patch),
                            freak_descriptor(patch)) == 0


def test_brightness_offset_invariance():
    patch = make_patch()
    assert hamming_distance(freak_descriptor(patch),
                            freak_descriptor(patch + 40.0)) == 0


def test_positive_contrast_scaling_invariance():
    patch = make_patch()
    assert hamming_distance(freak_descriptor(patch),
                            freak_descriptor(patch * 2.5)) == 0


def test_inverted_patch_flips_nearly_all_bits():
    patch = make_patch()
    dist = hamming_distance(freak_descriptor(patch),
                            freak_descriptor(255.0 - patch))
    assert dist > 0.95 * 256


def test_noisy_copy_closer_than_different_patch():
    patch = make_patch(seed=0)
    rng = np.random.default_rng(1)
    noisy = patch + rng.normal(0, 2.0, patch.shape)
    d_noisy = hamming_distance(freak_descriptor(patch),
                               freak_descriptor(noisy))
    d_diff = hamming_distance(freak_descriptor(patch),
                              freak_descriptor(make_patch(seed=7)))
    assert d_noisy < 0.15 * 256
    assert d_diff > 3 * d_noisy


def test_pack_descriptor_roundtrip_bits():
    desc = freak_descriptor(make_patch(), descriptor_bits=64)
    packed = pack_descriptor(desc)
    assert packed.shape == (8,)
    assert np.array_equal(np.unpackbits(packed), desc)


def test_comparison_pairs_deterministic_and_valid():
    pairs_a, pairs_b = comparison_pairs(50), comparison_pairs(50)
    assert np.array_equal(pairs_a, pairs_b)
    n_points = len(retinal_sampling_pattern()[0])
    assert pairs_a.min() >= 0 and pairs_a.max() < n_points
    assert np.all(pairs_a[:, 0] != pairs_a[:, 1])


def test_sample_retina_constant_patch():
    values = sample_retina(np.full((32, 32), 100.0))
    assert values == pytest.approx(np.full(len(values), 100.0))


def test_match_descriptors_finds_exact_match():
    descs = np.stack([freak_descriptor(make_patch(seed=s)) for s in range(4)])
    matches = match_descriptors(descs[:1], descs)
    assert matches == [(0, 0, 0)]


def test_hamming_distance_known_value():
    assert hamming_distance([1, 0, 1, 1], [1, 1, 0, 1]) == 2


@pytest.mark.parametrize("bad", [np.zeros((4, 4)), np.zeros((16, 16, 3)),
                                 np.full((16, 16), np.nan)])
def test_invalid_patch_rejected(bad):
    with pytest.raises(ValueError):
        freak_descriptor(bad)


def test_invalid_bits_rejected():
    with pytest.raises(ValueError):
        freak_descriptor(make_patch(), descriptor_bits=0)
    with pytest.raises(ValueError):
        freak_descriptor(make_patch(), descriptor_bits=10 ** 6)


def test_hamming_length_mismatch_rejected():
    with pytest.raises(ValueError):
        hamming_distance([1, 0], [1, 0, 1])


def test_match_validation():
    with pytest.raises(ValueError):
        match_descriptors(np.zeros((1, 8), int), np.zeros((1, 8), int))
    with pytest.raises(ValueError):
        match_descriptors(np.zeros((1, 8), int), np.zeros((3, 8), int),
                          ratio=1.5)
