"""Sepia tone filter for RGB images."""

from sepia_filter.sepia_filter import (
    apply_sepia,
    channel_means,
    make_test_image,
    sepia_matrix,
)

__all__ = ["apply_sepia", "channel_means", "make_test_image", "sepia_matrix"]
