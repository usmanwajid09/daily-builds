"""Tests for document_dewarping (column-wise curl model + inverse)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from document_dewarping import (
    dewarp_document,
    displacement_profile,
    make_document,
    mean_absolute_error,
    warp_document,
)


def test_sine_profile_zero_at_edges_max_in_middle():
    profile = displacement_profile(201, amplitude=18.0, kind="sine")
    assert profile.shape == (201,)
    assert profile[0] == pytest.approx(0.0) and profile[-1] == pytest.approx(0.0)
    assert profile.max() == pytest.approx(18.0)
    assert np.argmax(profile) == 100


def test_quadratic_profile_max_at_edges():
    profile = displacement_profile(201, amplitude=10.0, kind="quadratic")
    assert profile[0] == pytest.approx(10.0) and profile[-1] == pytest.approx(10.0)
    assert profile[100] == pytest.approx(0.0)


def test_zero_displacement_is_identity():
    doc = make_document()
    zeros = np.zeros(doc.shape[1])
    assert np.array_equal(warp_document(doc, zeros), doc)
    assert np.array_equal(dewarp_document(doc, zeros), doc)


def test_integer_displacement_roundtrip_exact_interior():
    doc = make_document()
    profile = np.full(doc.shape[1], 5.0)
    restored = dewarp_document(warp_document(doc, profile), profile)
    # Bottom 5 rows were pushed off the page; the rest is exact.
    assert np.array_equal(restored[:-5], doc[:-5])


def test_dewarp_recovers_curled_document():
    doc = make_document()
    profile = displacement_profile(doc.shape[1], amplitude=18.0)
    curled = warp_document(doc, profile)
    restored = dewarp_document(curled, profile)
    mae_before = mean_absolute_error(curled, doc)
    mae_after = mean_absolute_error(restored, doc)
    assert mae_before > 20
    assert mae_after < mae_before / 5


def test_warp_shifts_content_down():
    img = np.full((40, 20), 255, dtype=np.uint8)
    img[10, :] = 0
    warped = warp_document(img, np.full(20, 7.0))
    assert (warped[17] == 0).all()
    assert (warped[10] == 255).all()


def test_colour_document_supported():
    doc = np.stack([make_document()] * 3, axis=2)
    profile = displacement_profile(doc.shape[1], amplitude=12.0)
    restored = dewarp_document(warp_document(doc, profile), profile)
    assert restored.shape == doc.shape and restored.dtype == np.uint8
    assert mean_absolute_error(restored, doc) < mean_absolute_error(
        warp_document(doc, profile), doc)


def test_make_document_has_text_on_white():
    doc = make_document()
    assert doc.dtype == np.uint8
    assert (doc == 255).mean() > 0.7
    assert (doc < 100).sum() > 500


def test_mae_zero_for_identical():
    doc = make_document()
    assert mean_absolute_error(doc, doc) == 0.0


@pytest.mark.parametrize(
    "call",
    [
        lambda: displacement_profile(1),
        lambda: displacement_profile(100, kind="cubic"),
        lambda: displacement_profile(100, amplitude=np.nan),
        lambda: warp_document(make_document(), np.zeros(50)),
        lambda: warp_document(np.zeros((10, 10, 4)), np.zeros(10)),
        lambda: dewarp_document(make_document(), np.full(200, np.inf)),
        lambda: make_document(height=10),
        lambda: mean_absolute_error(np.zeros((4, 4)), np.zeros((5, 5))),
    ],
)
def test_validation_errors(call):
    with pytest.raises(ValueError):
        call()
