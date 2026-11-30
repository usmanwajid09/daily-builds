"""Black-hat morphological transform (numpy only)."""

from blackhat_transform.model import (
    blackhat_transform,
    closing,
    detect_dark_features,
    dilate,
    erode,
    opening,
)

__all__ = [
    "blackhat_transform",
    "closing",
    "detect_dark_features",
    "dilate",
    "erode",
    "opening",
]
