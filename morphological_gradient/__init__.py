"""Morphological gradient (dilation minus erosion)."""

from .morphological_gradient import (
    dilate,
    edge_pixel_count,
    erode,
    morphological_gradient,
    multiscale_morphological_gradient,
    structuring_element,
)

__all__ = [
    "dilate",
    "edge_pixel_count",
    "erode",
    "morphological_gradient",
    "multiscale_morphological_gradient",
    "structuring_element",
]
