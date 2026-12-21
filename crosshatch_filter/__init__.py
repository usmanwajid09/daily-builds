"""Darkness-driven crosshatch (engraving-style) filter for images."""

from crosshatch_filter.crosshatch_filter import (
    DEFAULT_THRESHOLDS,
    apply_crosshatch,
    hatch_masks,
    ink_coverage,
    make_test_image,
    to_grayscale,
)

__all__ = [
    "DEFAULT_THRESHOLDS", "apply_crosshatch", "hatch_masks",
    "ink_coverage", "make_test_image", "to_grayscale",
]
