"""Permutation feature importance, from scratch with numpy only.

Shuffling one feature at a time breaks its link to the target: the drop in
score versus the unshuffled baseline is that feature's importance. Works
with any fitted model that exposes a ``predict`` method.
"""

from dataclasses import dataclass

import numpy as np

__all__ = [
    "PermutationImportanceResult",
    "permutation_importance",
    "rank_features",
]

_SUPPORTED_SCORINGS = ("accuracy", "r2", "neg_mean_squared_error")


def _accuracy(model, X, y):
    return float(np.mean(np.asarray(model.predict(X)) == np.asarray(y)))


def _r2(model, X, y):
    y = np.asarray(y, dtype=float)
    y_pred = np.asarray(model.predict(X), dtype=float)
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


def _neg_mse(model, X, y):
    y = np.asarray(y, dtype=float)
    y_pred = np.asarray(model.predict(X), dtype=float)
    return -float(np.mean((y - y_pred) ** 2))


_SCORERS = {
    "accuracy": _accuracy,
    "r2": _r2,
    "neg_mean_squared_error": _neg_mse,
}


def _looks_like_classification(y):
    """True when y looks like discrete class labels, not a continuous target."""
    y = np.asarray(y)
    if y.dtype == bool:
        return True
    if np.issubdtype(y.dtype, np.integer):
        return True
    if np.issubdtype(y.dtype, np.floating):
        unique = np.unique(y)
        if len(unique) <= 10 and np.all(np.equal(unique, np.floor(unique))):
            return True
    return False


@dataclass
class PermutationImportanceResult:
    """Result of :func:`permutation_importance`.

    Attributes:
        importances: array of shape (n_features, n_repeats) — the score drop
            for each feature on each repeat.
        importances_mean: mean importance per feature, shape (n_features,).
        importances_std: std of importance per feature, shape (n_features,).
        baseline_score: score of the model on the unshuffled data.
        feature_names: optional names for the features (else None).
    """

    importances: np.ndarray
    importances_mean: np.ndarray
    importances_std: np.ndarray
    baseline_score: float
    feature_names: list | None = None


def permutation_importance(model, X, y, scoring=None, n_repeats=5,
                           random_state=None, feature_names=None):
    """Compute permutation feature importance for a fitted model.

    Args:
        model: any fitted model with a callable ``predict`` method.
        X: 2D array of shape (n_samples, n_features).
        y: 1D array of shape (n_samples,).
        scoring: None (auto: accuracy for classification-like y, else R²),
            "accuracy", "r2", "neg_mean_squared_error", or a callable
            ``scoring(model, X, y) -> float``.
        n_repeats: number of times each feature is shuffled (>= 1).
        random_state: int seed for the shuffling RNG, or None.
        feature_names: optional list of names, one per feature.

    Returns:
        PermutationImportanceResult with per-feature importances.

    Importance for feature j = baseline_score - mean score after
    shuffling column j (averaged over the repeats).
    """
    if not callable(getattr(model, "predict", None)):
        raise ValueError("model must have a callable 'predict' method")
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got {X.ndim}D with shape {X.shape}")
    y = np.asarray(y)
    if y.ndim != 1:
        y = y.reshape(-1)
    if len(y) != X.shape[0]:
        raise ValueError(
            f"y length ({len(y)}) must match number of rows in X ({X.shape[0]})"
        )
    if isinstance(n_repeats, bool) or not isinstance(n_repeats, (int, np.integer)):
        raise ValueError(f"n_repeats must be an int >= 1, got {n_repeats!r}")
    if n_repeats < 1:
        raise ValueError(f"n_repeats must be >= 1, got {n_repeats}")
    if isinstance(random_state, bool) or (
        random_state is not None
        and not isinstance(random_state, (int, np.integer))
    ):
        raise ValueError(
            f"random_state must be an int or None, got {random_state!r}"
        )
    if feature_names is not None:
        feature_names = list(feature_names)
        if len(feature_names) != X.shape[1]:
            raise ValueError(
                f"feature_names length ({len(feature_names)}) must match "
                f"number of features ({X.shape[1]})"
            )

    if scoring is None:
        scorer = _accuracy if _looks_like_classification(y) else _r2
    elif callable(scoring):
        scorer = scoring
    elif isinstance(scoring, str):
        if scoring not in _SCORERS:
            raise ValueError(
                f"unknown scoring {scoring!r}; must be one of "
                f"{list(_SCORERS)} or a callable"
            )
        scorer = _SCORERS[scoring]
    else:
        raise ValueError(
            "scoring must be None, a supported string, or a callable, "
            f"got {scoring!r}"
        )

    rng = np.random.default_rng(random_state)
    baseline = float(scorer(model, X, y))
    n_features = X.shape[1]
    importances = np.zeros((n_features, n_repeats), dtype=float)
    for j in range(n_features):
        for r in range(n_repeats):
            X_shuffled = X.copy()
            X_shuffled[:, j] = X_shuffled[rng.permutation(X.shape[0]), j]
            importances[j, r] = baseline - float(scorer(model, X_shuffled, y))

    return PermutationImportanceResult(
        importances=importances,
        importances_mean=importances.mean(axis=1),
        importances_std=importances.std(axis=1),
        baseline_score=baseline,
        feature_names=feature_names,
    )


def rank_features(result):
    """Indices of features sorted by descending mean importance."""
    return [int(i) for i in np.argsort(-np.asarray(result.importances_mean))]
