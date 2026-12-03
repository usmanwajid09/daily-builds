"""Demo: ARD regression recovers a sparse signal and prunes the rest.

True model: y = 3*x0 - 2*x2 + 1.5*x5 + noise, with 10 features in
total — only 3 are relevant, the other 7 are pure noise. ARD should
recover coefficients close to [3, 0, -2, 0, 0, 1.5, 0, 0, 0, 0] and
drive the precisions of the irrelevant features far above the
relevant ones.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ard_regression.model import ARDRegressor

TRUE_COEF = np.array([3.0, 0.0, -2.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0])
NOISE_STD = 0.1


def make_data(n_samples, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, len(TRUE_COEF)))
    y = X @ TRUE_COEF + rng.normal(0, NOISE_STD, size=n_samples)
    return X, y


def main():
    X_train, y_train = make_data(200, seed=42)
    X_test, y_test = make_data(100, seed=7)

    # A tighter prune threshold than the 1e6 default: the two weakest
    # noise features end up with alpha ~1e4, which is already "pruned
    # to zero" in practice but below the default cut-off.
    model = ARDRegressor(prune_threshold=1e3)
    model.fit(X_train, y_train)

    print("True coefficients:      %s"
          % np.array2string(TRUE_COEF, precision=3, suppress_small=True))
    print("Recovered coefficients: %s"
          % np.array2string(model.coef_, precision=3, suppress_small=True))
    print()
    print("Per-feature precision alpha (large = irrelevant, pruned):")
    for j in range(len(TRUE_COEF)):
        alpha = model.alpha_[j]
        print("  feature %d: alpha=%12.3g  coef=%+.4f  %s"
              % (j, alpha, model.coef_[j],
                 "RELEVANT" if TRUE_COEF[j] != 0 else "irrelevant"))
    print()
    print("Intercept: %.4f" % model.intercept_)
    print("Noise precision beta: %.1f (true 1/sigma^2 = %.1f)"
          % (model.beta_, 1.0 / NOISE_STD ** 2))
    print("Log marginal likelihood: %.2f (started at %.2f, %d iterations)"
          % (model.log_evidence_, model.log_evidence_history_[0],
             model.n_iter_))
    print("Pruned features: %s"
          % np.where(~model.active_)[0].tolist())
    print("Test R^2: %.4f" % model.score(X_test, y_test))

    rel_err = np.abs(model.coef_[TRUE_COEF != 0] - TRUE_COEF[TRUE_COEF != 0])
    irrel_max = np.abs(model.coef_[TRUE_COEF == 0]).max()
    print()
    print("Max |error| on relevant coefficients: %.4f" % rel_err.max())
    print("Max |coefficient| on irrelevant features: %.4f" % irrel_max)


if __name__ == "__main__":
    main()
