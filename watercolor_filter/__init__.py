"""Watercolor filter: edge-preserving washes, quantised pigment."""

from watercolor_filter.watercolor_filter import (
    apply_watercolor,
    make_test_image,
    quantize_colors,
    unique_colour_count,
)

__all__ = [
    "apply_watercolor", "make_test_image", "quantize_colors",
    "unique_colour_count",
]
