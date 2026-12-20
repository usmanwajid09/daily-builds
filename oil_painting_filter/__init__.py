"""Oil-painting (majority intensity bin) filter for RGB images."""

from oil_painting_filter.oil_painting_filter import (
    apply_oil_painting,
    intensity_bins,
    make_test_image,
    mean_gradient_magnitude,
)

__all__ = [
    "apply_oil_painting", "intensity_bins", "make_test_image",
    "mean_gradient_magnitude",
]
