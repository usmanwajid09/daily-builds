"""Bayer ordered dithering (2x2/4x4/8x8) for grayscale and colour."""

from .ordered_dithering import bayer_matrix, ordered_dither

__all__ = ["bayer_matrix", "ordered_dither"]
