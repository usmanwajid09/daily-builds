"""Clickbait headline detector — hand-crafted features + Multinomial Naive Bayes.

Stdlib only. See :mod:`clickbait_detector.detector` for the implementation.
"""

from clickbait_detector.detector import (
    ClickbaitDetector,
    DATASET,
    evaluate,
    extract_features,
    predict,
    predict_proba,
    split_dataset,
    train,
)

__all__ = [
    "ClickbaitDetector",
    "DATASET",
    "evaluate",
    "extract_features",
    "predict",
    "predict_proba",
    "split_dataset",
    "train",
]
