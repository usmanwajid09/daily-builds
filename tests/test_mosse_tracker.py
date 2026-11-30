"""Tests for mosse_tracker."""

import numpy as np
import pytest

from mosse_tracker.model import MosseTracker, box_iou, track_sequence
from mosse_tracker.demo import make_sequence


def test_tracks_moving_square_accurately():
    frames, true_boxes = make_sequence()
    tracked = track_sequence(frames, true_boxes[0])
    assert len(tracked) == len(frames)
    errors = []
    for tracked_box, true_box in zip(tracked, true_boxes):
        tc = (tracked_box[0] + tracked_box[2] / 2.0,
              tracked_box[1] + tracked_box[3] / 2.0)
        rc = (true_box[0] + true_box[2] / 2.0,
              true_box[1] + true_box[3] / 2.0)
        errors.append(float(np.hypot(tc[0] - rc[0], tc[1] - rc[1])))
    assert np.mean(errors) < 1.0
    assert np.max(errors) < 2.0


def test_mean_iou_is_high():
    frames, true_boxes = make_sequence()
    tracked = track_sequence(frames, true_boxes[0])
    ious = [box_iou(t, r) for t, r in zip(tracked, true_boxes)]
    assert np.mean(ious) > 0.9


def test_static_object_stays_put():
    rng = np.random.default_rng(0)
    frames = []
    for _ in range(5):
        frame = rng.normal(30.0, 2.0, size=(60, 80))
        frame[20:30, 20:30] = 200.0
        frames.append(np.clip(frame, 0, 255))
    tracked = track_sequence(frames, (20, 20, 10, 10))
    for box in tracked:
        assert box == (20, 20, 10, 10)


def test_init_returns_given_bbox():
    frames, true_boxes = make_sequence()
    tracker = MosseTracker()
    assert tracker.init(frames[0], true_boxes[0]) == true_boxes[0]


def test_update_before_init_raises():
    tracker = MosseTracker()
    with pytest.raises(RuntimeError, match="init"):
        tracker.update(np.zeros((20, 20)))


def test_bbox_outside_image_raises():
    frames, _ = make_sequence()
    tracker = MosseTracker()
    with pytest.raises(ValueError, match="inside the image"):
        tracker.init(frames[0], (70, 50, 20, 20))


def test_bbox_with_zero_size_raises():
    frames, _ = make_sequence()
    tracker = MosseTracker()
    with pytest.raises(ValueError, match=">= 1"):
        tracker.init(frames[0], (10, 10, 0, 10))


def test_non_2d_frame_raises():
    tracker = MosseTracker()
    with pytest.raises(ValueError, match="2-D"):
        tracker.init(np.zeros((5, 5, 3)), (0, 0, 3, 3))


def test_invalid_learning_rate_raises():
    with pytest.raises(ValueError, match="learning_rate"):
        MosseTracker(learning_rate=0.0)
    with pytest.raises(ValueError, match="learning_rate"):
        MosseTracker(learning_rate=1.5)


def test_empty_frame_list_raises():
    with pytest.raises(ValueError, match="must not be empty"):
        track_sequence([], (0, 0, 5, 5))


def test_box_iou_known_values():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0
    assert box_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1 / 3)


def test_update_returns_int_bbox_within_frame():
    frames, true_boxes = make_sequence()
    tracker = MosseTracker()
    tracker.init(frames[0], true_boxes[0])
    for frame in frames[1:]:
        x, y, w, h = tracker.update(frame)
        assert all(isinstance(v, int) for v in (x, y, w, h))
        assert 0 <= x and 0 <= y
        assert x + w <= 80 and y + h <= 60
