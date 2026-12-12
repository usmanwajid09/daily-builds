"""Platt-scaling calibration for a linear scorer."""
from .calibrated_classifier_platt import (
    CalibratedClassifierPlatt, brier_score, log_loss)
__all__ = ["CalibratedClassifierPlatt", "brier_score", "log_loss"]
