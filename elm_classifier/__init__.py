"""Extreme Learning Machine classifier: random tanh hidden layer + ridge readout."""
from .model import ELMClassifier, make_blobs

__all__ = ["ELMClassifier", "make_blobs"]
