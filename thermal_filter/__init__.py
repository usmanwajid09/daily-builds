"""Thermal-camera false-colour filter for images."""

from thermal_filter.thermal_filter import (
    PALETTES,
    apply_thermal,
    make_test_image,
    mean_temperature,
    palette_lut,
    temperature_map,
    to_grayscale,
)

__all__ = [
    "PALETTES", "apply_thermal", "make_test_image", "mean_temperature",
    "palette_lut", "temperature_map", "to_grayscale",
]
