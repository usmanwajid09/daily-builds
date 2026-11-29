"""Masks 20% of a correlated dataset at random, imputes it, and compares against mean imputation."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from iterative_imputer.model import IterativeImputer


def make_data(seed: int = 42, n: int = 300):
    rng = np.random.default_rng(seed)
    # Correlated features so regression imputation beats the column mean.
    x1 = rng.normal(0, 1, size=n)
    x2 = 0.8 * x1 + rng.normal(0, 0.6, size=n)
    x3 = x1 + x2 + rng.normal(0, 0.5, size=n)
    return np.column_stack([x1, x2, x3])


def main():
    rng = np.random.default_rng(7)
    X = make_data()
    mask = rng.random(X.shape) < 0.20
    X_missing = X.copy()
    X_missing[mask] = np.nan
    n_missing = int(np.sum(mask))
    print(f"Shape: {X.shape}, missing entries: {n_missing} "
          f"({100 * n_missing / X.size:.1f}%)")

    imputer = IterativeImputer(max_iter=10, tol=1e-3, alpha=1.0)
    X_imputed = imputer.fit_transform(X_missing)
    assert not np.isnan(X_imputed).any(), "NaNs remain after imputation"
    rmse = float(np.sqrt(np.mean((X_imputed[mask] - X[mask]) ** 2)))

    # Baseline: fill with column means.
    means = np.nanmean(X_missing, axis=0)
    X_mean = X_missing.copy()
    for j in range(X.shape[1]):
        X_mean[mask[:, j], j] = means[j]
    rmse_mean = float(np.sqrt(np.mean((X_mean[mask] - X[mask]) ** 2)))

    print(f"Imputation rounds run: {imputer.n_iter_} (max_iter=10)")
    print(f"Iterative imputation RMSE on masked entries: {rmse:.4f}")
    print(f"Mean imputation RMSE on masked entries: {rmse_mean:.4f}")
    print(f"Improvement over mean imputation: "
          f"{100 * (rmse_mean - rmse) / rmse_mean:.1f}%")
    print(f"Columns with missing values: {imputer.missing_columns_.tolist()}")
    print(f"First 5 imputed rows:\n{np.round(X_imputed[:5], 3).tolist()}")


if __name__ == "__main__":
    main()
