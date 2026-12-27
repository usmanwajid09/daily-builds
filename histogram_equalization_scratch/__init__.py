"""Histogram equalization from scratch."""
from .histogram_equalization_scratch import (compute_cdf, compute_histogram,
    contrast_metrics, equalization_mapping, equalize_histogram,
    histogram_equalization)
__all__ = ["compute_cdf", "compute_histogram", "contrast_metrics",
           "equalization_mapping", "equalize_histogram", "histogram_equalization"]
