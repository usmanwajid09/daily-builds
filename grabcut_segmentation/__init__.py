"""GrabCut-style foreground segmentation (numpy only)."""

from grabcut_segmentation.model import (
    fit_gmm,
    gmm_negative_log_likelihood,
    iou_score,
    segment,
)

__all__ = [
    "segment",
    "iou_score",
    "fit_gmm",
    "gmm_negative_log_likelihood",
]
