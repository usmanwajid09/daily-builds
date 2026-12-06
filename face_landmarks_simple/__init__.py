"""Simple facial landmark detection on synthetic faces, numpy only."""

from .face_landmarks_simple import (
    detect_landmarks,
    detect_skin_mask,
    find_face_bbox,
    make_synthetic_face,
)

__all__ = [
    "detect_landmarks",
    "detect_skin_mask",
    "find_face_bbox",
    "make_synthetic_face",
]
