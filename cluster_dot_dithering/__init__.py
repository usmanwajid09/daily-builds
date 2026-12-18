"""Clustered-dot halftone screening (classic print dithering)."""

from cluster_dot_dithering.cluster_dot_dithering import (
    block_mean_mse,
    cluster_dot_dither,
    cluster_matrix,
    cluster_thresholds,
    compare_cluster_dot,
    make_test_image,
    mse,
    plain_threshold,
)

__all__ = [
    "block_mean_mse", "cluster_dot_dither", "cluster_matrix",
    "cluster_thresholds", "compare_cluster_dot", "make_test_image",
    "mse", "plain_threshold",
]
