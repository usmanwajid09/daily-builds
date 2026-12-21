"""Classic halftone dot-screen filter for images."""

from halftone_filter.halftone_filter import (
    apply_halftone,
    cell_darkness,
    dot_radius,
    ink_coverage,
    make_test_image,
    to_grayscale,
)

__all__ = [
    "apply_halftone", "cell_darkness", "dot_radius", "ink_coverage",
    "make_test_image", "to_grayscale",
]
