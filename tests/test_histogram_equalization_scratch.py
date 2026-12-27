import numpy as np
import pytest
from histogram_equalization_scratch.histogram_equalization_scratch import (
    compute_cdf, compute_histogram, contrast_metrics, equalization_mapping,
    equalize_histogram)

def _low_contrast(seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(0.5 + rng.normal(0, 0.04, (64, 64)), 0, 1)

def test_histogram_counts_sum():
    counts, centres = compute_histogram(_low_contrast(), 64)
    assert counts.sum() == 64 * 64 and len(centres) == 64

def test_cdf_monotonic_ends_at_one():
    counts, _ = compute_histogram(_low_contrast(), 32)
    cdf = compute_cdf(counts)
    assert np.all(np.diff(cdf) >= 0) and cdf[-1] == pytest.approx(1.0)

def test_equalized_range_full():
    out = equalize_histogram(_low_contrast())
    assert out.min() == pytest.approx(0.0) and out.max() == pytest.approx(1.0)

def test_std_increases():
    img = _low_contrast()
    assert equalize_histogram(img).std() > img.std() * 2

def test_entropy_roughly_preserved():
    # equalization is a monotonic remap: it spreads contrast (std/range)
    # but cannot create information, so entropy stays about the same
    img = _low_contrast(1)
    before = contrast_metrics(img)["entropy_bits"]
    after = contrast_metrics(equalize_histogram(img))["entropy_bits"]
    assert after == pytest.approx(before, abs=0.15)

def test_constant_image_unchanged():
    img = np.full((10, 10), 0.4)
    assert np.allclose(equalize_histogram(img), 0.4)

def test_mapping_monotonic():
    m = equalization_mapping(_low_contrast(2))
    assert np.all(np.diff(m) >= -1e-12)
    assert m.min() >= 0 and m.max() <= 1

def test_order_preserved():
    img = _low_contrast(3)
    out = equalize_histogram(img)
    order = np.argsort(img.ravel())
    assert np.all(np.diff(out.ravel()[order]) >= -1e-12)

def test_two_level_image():
    img = np.zeros((10, 10)); img[:, 5:] = 0.6
    out = equalize_histogram(img)
    assert set(np.unique(out)) == {0.0, 1.0}

def test_uint8_input():
    img = (np.random.default_rng(4).normal(128, 10, (32, 32))).clip(0, 255).astype(np.uint8)
    out = equalize_histogram(img)
    assert out.max() == pytest.approx(1.0) and out.std() > img.std() / 255

def test_contrast_metrics_values():
    img = np.zeros((10, 10)); img[:, 5:] = 1.0
    m = contrast_metrics(img)
    assert m["mean"] == pytest.approx(0.5) and m["dynamic_range"] == pytest.approx(1.0)
    assert m["entropy_bits"] == pytest.approx(1.0)

def test_invalid_inputs():
    with pytest.raises(ValueError): equalize_histogram(np.zeros((4, 4, 3)))
    with pytest.raises(ValueError): equalize_histogram(np.full((4, 4), 1.5))
    with pytest.raises(ValueError): equalize_histogram(np.zeros((4, 4)), num_bins=1)
    with pytest.raises(ValueError): compute_cdf(np.zeros(5))

def test_custom_bins():
    out = equalize_histogram(_low_contrast(5), num_bins=16)
    assert len(np.unique(out)) <= 16
