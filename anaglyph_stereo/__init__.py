"""Red-cyan anaglyph generation from a stereo pair."""
from .anaglyph_stereo import METHODS, luminance, make_anaglyph, shift_image

__all__ = ["METHODS", "luminance", "make_anaglyph", "shift_image"]
