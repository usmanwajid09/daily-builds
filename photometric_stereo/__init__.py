"""Photometric stereo from scratch (numpy only)."""

from photometric_stereo.stereo import (
    mean_angular_error,
    photometric_stereo,
    render_normal_map,
    synthetic_sphere_images,
)

__all__ = [
    "photometric_stereo",
    "synthetic_sphere_images",
    "mean_angular_error",
    "render_normal_map",
]
