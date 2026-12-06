"""Tests for chromatic_aberration_correction."""

import numpy as np
import pytest

from chromatic_aberration_correction import (
    apply_chromatic_aberration,
    correct_chromatic_aberration,
    estimate_scale,
    resample_channel,
)
from chromatic_aberration_correction.demo import (
    make_test_image,
    mean_abs_channel_diff,
)

RED_SCALE = 1.015
BLUE_SCALE = 0.985


def make_aberrated():
    """Synthetic image with a known aberration applied."""
    clean = make_test_image()
    aberrated = apply_chromatic_aberration(clean, RED_SCALE, BLUE_SCALE)
    return clean, aberrated


def test_correction_recovers_scales():
    """Estimated correction scales match 1 / applied scale within 0.003."""
    _, aberrated = make_aberrated()
    _, scales = correct_chromatic_aberration(aberrated)
    assert abs(scales["red"] - 1.0 / RED_SCALE) < 0.003
    assert abs(scales["blue"] - 1.0 / BLUE_SCALE) < 0.003


def test_misalignment_decreases_after_correction():
    clean, aberrated = make_aberrated()
    corrected, _ = correct_chromatic_aberration(aberrated)
    before = mean_abs_channel_diff(aberrated, channel=0)
    after = mean_abs_channel_diff(corrected, channel=0)
    assert after < before
    assert after < 0.5 * before


def test_blue_misalignment_decreases_after_correction():
    _, aberrated = make_aberrated()
    corrected, _ = correct_chromatic_aberration(aberrated)
    before = mean_abs_channel_diff(aberrated, channel=2)
    after = mean_abs_channel_diff(corrected, channel=2)
    assert after < 0.5 * before


def test_corrected_image_shape_and_dtype_preserved():
    _, aberrated = make_aberrated()
    corrected, _ = correct_chromatic_aberration(aberrated)
    assert corrected.shape == aberrated.shape
    assert corrected.dtype == aberrated.dtype


def test_green_channel_unchanged_by_correction():
    _, aberrated = make_aberrated()
    corrected, _ = correct_chromatic_aberration(aberrated)
    assert np.array_equal(corrected[:, :, 1], aberrated[:, :, 1])


def test_resample_scale_one_returns_input():
    channel = make_test_image()[:, :, 0].astype(np.float64)
    centre = ((channel.shape[0] - 1) / 2.0, (channel.shape[1] - 1) / 2.0)
    out = resample_channel(channel, 1.0, centre)
    assert np.allclose(out, channel, atol=1e-9)


def test_resample_scale_above_one_expands():
    # A bright dot off-centre moves further from the centre when expanded.
    channel = np.zeros((21, 21))
    channel[10, 14] = 255.0
    out = resample_channel(channel, 2.0, (10.0, 10.0))
    # The dot's peak moves from col 14 to col 18 (offset 4 -> 8).
    assert int(np.unravel_index(np.argmax(out), out.shape)[1]) == 18


def test_apply_increases_misalignment():
    clean = make_test_image()
    aberrated = apply_chromatic_aberration(clean, RED_SCALE, BLUE_SCALE)
    before = mean_abs_channel_diff(clean, channel=0)
    after = mean_abs_channel_diff(aberrated, channel=0)
    assert before == pytest.approx(0.0, abs=1e-9)
    assert after > 1.0


def test_estimate_scale_clean_image_is_near_one():
    clean = make_test_image()
    assert abs(estimate_scale(clean, "red") - 1.0) < 0.003
    assert abs(estimate_scale(clean, "blue") - 1.0) < 0.003


def test_invalid_inputs_raise_value_error():
    clean = make_test_image()
    with pytest.raises(ValueError):
        correct_chromatic_aberration(clean[:, :, 0])  # 2D, not HxWx3
    with pytest.raises(ValueError):
        correct_chromatic_aberration(np.zeros((10, 12, 4)))  # wrong channels
    with pytest.raises(ValueError):
        correct_chromatic_aberration(np.zeros((0, 12, 3)))  # empty
    with pytest.raises(ValueError):
        correct_chromatic_aberration(np.zeros((10, 12, 3)) * np.nan)  # non-finite
    with pytest.raises(ValueError):
        estimate_scale(clean, "green")  # bad channel name
    with pytest.raises(ValueError):
        estimate_scale(clean, "yellow")  # bad channel name
    with pytest.raises(ValueError):
        resample_channel(clean[:, :, 0], 0.0, (47.5, 63.5))  # non-positive scale
    with pytest.raises(ValueError):
        resample_channel(clean[:, :, 0], -1.5, (47.5, 63.5))  # negative scale
    with pytest.raises(ValueError):
        apply_chromatic_aberration(clean, 1.0, 0.0)  # non-positive scale
    with pytest.raises(ValueError):
        estimate_scale(np.zeros((10, 12, 3)))  # flat image: no edges


def test_package_exports():
    import chromatic_aberration_correction as pkg

    for name in (
        "apply_chromatic_aberration",
        "correct_chromatic_aberration",
        "estimate_scale",
        "resample_channel",
    ):
        assert hasattr(pkg, name)
