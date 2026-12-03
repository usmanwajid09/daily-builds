"""HSV colour segmentation from scratch (RGB->HSV, range masks, bbox)."""
from .segmentation import rgb_to_hsv, segment_hsv, largest_region_bbox

__all__ = ["rgb_to_hsv", "segment_hsv", "largest_region_bbox"]
