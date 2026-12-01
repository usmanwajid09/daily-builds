"""Bayesian optimisation with a Gaussian-process surrogate."""

from bayesian_optimization.model import (
    BayesianOptimizer,
    GaussianProcess,
    expected_improvement,
    random_search,
    rbf_kernel,
)

__all__ = [
    "BayesianOptimizer",
    "GaussianProcess",
    "expected_improvement",
    "random_search",
    "rbf_kernel",
]
