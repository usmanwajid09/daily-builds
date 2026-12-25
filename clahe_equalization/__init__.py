"""CLAHE contrast-limited adaptive histogram equalisation."""

from .clahe_equalization import clahe, clipped_histogram, histogram_equalization

__all__ = ["clahe", "histogram_equalization", "clipped_histogram"]
