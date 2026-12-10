"""Elastic Net CV on sparse synthetic data."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from elastic_net_cv.elastic_net_cv import ElasticNetCV

def main():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 15)) * np.linspace(1, 5, 15)
    true = np.zeros(15); true[[0, 3, 7, 11]] = [3.0, -2.0, 1.5, 2.5]
    y = X @ true + 4.0 + rng.normal(scale=1.0, size=200)
    model = ElasticNetCV(l1_ratio=[0.2, 0.5, 0.9], cv=5).fit(X, y)
    print(f"ElasticNetCV R2: {model.score(X, y):.3f}  best_alpha: {model.best_alpha_:.4g}"
          f"  best_l1_ratio: {model.best_l1_ratio_}")
    print("nonzero coefs:", int(np.sum(np.abs(model.coef_) > 1e-6)),
          "of", len(true), " intercept:", round(model.intercept_, 3))
    print("coef:", np.round(model.coef_, 3).tolist())

if __name__ == "__main__":
    main()
