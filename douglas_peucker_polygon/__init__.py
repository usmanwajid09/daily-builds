"""Ramer-Douglas-Peucker simplification, from scratch (numpy only)."""

from douglas_peucker_polygon.douglas_peucker import (
    perpendicular_distance,
    simplify_polygon,
    simplify_polyline,
)

__all__ = ["perpendicular_distance", "simplify_polygon", "simplify_polyline"]
