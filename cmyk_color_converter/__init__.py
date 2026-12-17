"""RGB <-> CMYK conversion, from scratch (numpy only)."""

from cmyk_color_converter.cmyk_color_converter import (
    cmyk_to_rgb,
    rgb_to_cmyk,
    total_ink_coverage,
)

__all__ = ["cmyk_to_rgb", "rgb_to_cmyk", "total_ink_coverage"]
