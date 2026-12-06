"""Tests for face_landmarks_simple."""

import numpy as np
import pytest

from face_landmarks_simple import (
    detect_landmarks,
    detect_skin_mask,
    find_face_bbox,
    make_synthetic_face,
)

LANDMARK_KEYS = (
    "left_eye",
    "right_eye",
    "nose_tip",
    "mouth_left",
    "mouth_right",
    "mouth_center",
)


def _face():
    return make_synthetic_face(height=120, width=100, seed=0)


def test_landmarks_found_on_synthetic_face():
    image, _ = _face()
    result = detect_landmarks(image)
    assert set(LANDMARK_KEYS).issubset(result)
    assert "face_bbox" in result


def test_eye_positions_close_to_ground_truth():
    image, truth = _face()
    result = detect_landmarks(image)
    for key in ("left_eye", "right_eye"):
        dr = result[key][0] - truth[key][0]
        dc = result[key][1] - truth[key][1]
        assert abs(dr) <= 3.0, f"{key} row error {dr}"
        assert abs(dc) <= 3.0, f"{key} col error {dc}"


def test_mouth_positions_close_to_ground_truth():
    image, truth = _face()
    result = detect_landmarks(image)
    for key in ("mouth_left", "mouth_right", "mouth_center"):
        dr = result[key][0] - truth[key][0]
        dc = result[key][1] - truth[key][1]
        assert abs(dr) <= 3.0, f"{key} row error {dr}"
        assert abs(dc) <= 3.0, f"{key} col error {dc}"


def test_mouth_corners_ordered_left_right():
    image, _ = _face()
    result = detect_landmarks(image)
    assert result["mouth_left"][1] < result["mouth_center"][1]
    assert result["mouth_center"][1] < result["mouth_right"][1]
    assert result["mouth_left"][1] < result["mouth_right"][1]


def test_face_bbox_contains_eyes():
    image, truth = _face()
    result = detect_landmarks(image)
    r0, c0, r1, c1 = result["face_bbox"]
    for key in ("left_eye", "right_eye"):
        r, c = truth[key]
        assert r0 <= r < r1
        assert c0 <= c < c1


def test_skin_mask_covers_face_centre_not_corners():
    image, _ = _face()
    mask = detect_skin_mask(image)
    assert mask[60, 50]  # face centre is skin
    assert not mask[0, 0]
    assert not mask[0, 99]
    assert not mask[119, 0]
    assert not mask[119, 99]
    assert mask.dtype == bool


def test_no_face_image_raises_value_error():
    blank = np.zeros((80, 80, 3), dtype=np.uint8)
    blank[:, :] = (40, 70, 130)  # background only, no skin pixels
    with pytest.raises(ValueError, match="no face detected"):
        detect_landmarks(blank)


def test_invalid_inputs_raise_value_error():
    image, _ = _face()
    with pytest.raises(ValueError):
        detect_landmarks(image[:, :, 0])  # 2D array
    with pytest.raises(ValueError):
        detect_landmarks(image[:, :, :2])  # wrong channel count
    with pytest.raises(ValueError):
        detect_landmarks(np.zeros((0, 10, 3), dtype=np.uint8))  # empty
    with pytest.raises(ValueError):
        detect_landmarks(np.zeros((10, 10, 4), dtype=np.uint8))  # 4 channels
    with pytest.raises(ValueError):
        detect_landmarks("not an image")


def test_landmarks_dict_has_all_six_keys():
    image, _ = _face()
    result = detect_landmarks(image)
    for key in LANDMARK_KEYS:
        assert key in result
        assert isinstance(result[key], tuple)
        assert len(result[key]) == 2


def test_landmark_coordinates_inside_image_bounds():
    image, _ = _face()
    h, w, _ = image.shape
    result = detect_landmarks(image)
    for key in LANDMARK_KEYS:
        r, c = result[key]
        assert 0 <= r < h, f"{key} row {r} out of bounds"
        assert 0 <= c < w, f"{key} col {c} out of bounds"


def test_find_face_bbox_matches_synthetic_face():
    image, _ = _face()
    r0, c0, r1, c1 = find_face_bbox(detect_skin_mask(image))
    # Ellipse centre (60, 50), radii (40, 36): rows 20..100, cols 14..86.
    assert r0 == 20 and r1 == 101
    assert c0 == 14 and c1 == 87


def test_float_image_accepted():
    image, truth = _face()
    result = detect_landmarks(image.astype(np.float64))
    assert abs(result["left_eye"][0] - truth["left_eye"][0]) <= 3.0
