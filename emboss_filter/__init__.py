"""Emboss (stamped-metal) filter for RGB images."""

from emboss_filter.emboss_filter import (
    apply_emboss,
    convolve2d,
    emboss_kernel,
    luminance,
    make_test_image,
)

__all__ = [
    "apply_emboss", "convolve2d", "emboss_kernel", "luminance",
    "make_test_image",
]
