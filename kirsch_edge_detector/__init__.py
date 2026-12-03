"""Kirsch compass edge operator (8 directional 3x3 kernels)."""
from .edges import KIRSCH_KERNELS, DIRECTION_NAMES, kirsch_edges, convolve_3x3

__all__ = ["KIRSCH_KERNELS", "DIRECTION_NAMES", "kirsch_edges", "convolve_3x3"]
