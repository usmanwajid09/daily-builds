"""Simple shadow detection (darkness + blue chromaticity) and removal
by illumination scaling on a synthetic scene."""

from .shadow_removal import (
    detect_shadow,
    evaluate_shadow,
    make_synthetic_scene,
    remove_shadow,
)

__all__ = ["make_synthetic_scene", "detect_shadow", "remove_shadow", "evaluate_shadow"]
