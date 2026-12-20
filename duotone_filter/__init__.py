"""Duotone (two-colour gradient) filter for RGB images."""

from duotone_filter.duotone_filter import (
    apply_duotone,
    duotone_palette,
    luminance,
    make_test_image,
)

__all__ = [
    "apply_duotone", "duotone_palette", "luminance", "make_test_image",
]
