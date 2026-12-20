"""Posterize (colour quantization) filter for RGB images."""

from posterize_filter.posterize_filter import (
    apply_posterize,
    make_test_image,
    posterize_curve,
    unique_colour_count,
)

__all__ = [
    "apply_posterize", "make_test_image", "posterize_curve",
    "unique_colour_count",
]
