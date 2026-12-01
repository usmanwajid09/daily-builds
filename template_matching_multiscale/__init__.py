"""Multi-scale NCC template matching (numpy only)."""

from template_matching_multiscale.model import (
    downsample,
    match_template,
    match_template_multiscale,
    ncc_map,
    resize_image,
)

__all__ = [
    "match_template_multiscale",
    "match_template",
    "ncc_map",
    "resize_image",
    "downsample",
]
