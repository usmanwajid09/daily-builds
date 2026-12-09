"""SimHash near-duplicate detection."""
from .simhash import (DuplicateDetector, hamming_distance, similarity,
                      simhash, tokenize)

__all__ = ["DuplicateDetector", "hamming_distance", "similarity",
           "simhash", "tokenize"]
