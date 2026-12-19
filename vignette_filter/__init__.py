"""Vignette (corner-darkening) filter for RGB images."""

from vignette_filter.vignette_filter import (
    apply_vignette,
    make_test_image,
    vignette_mask,
)

__all__ = ["apply_vignette", "make_test_image", "vignette_mask"]
