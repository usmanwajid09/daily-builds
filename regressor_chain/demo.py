"""Regressor chain on correlated multioutput targets."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from regressor_chain.regressor_chain import RegressorChain

def main():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(300, 4))
    y1 = X @ [1.0, -2.0, 0.5, 0.0] + 3.0 + rng.normal(scale=0.3, size=300)
    y2 = 0.8 * y1 + X @ [0.0, 0.0, 1.0, -1.0] + rng.normal(scale=0.3, size=300)
    y3 = -0.5 * y2 + 0.3 * y1 + 2.0 + rng.normal(scale=0.3, size=300)
    Y = np.column_stack([y1, y2, y3])
    model = RegressorChain(alpha=1.0).fit(X, Y)
    print(f"Chain mean R2: {model.score(X, Y):.3f}  order: {model.order_}")
    print("coef lengths per link:", [len(c) for c in model.coefs_])
    print("First prediction:", np.round(model.predict(X[:1])[0], 3).tolist(),
          "true:", np.round(Y[0], 3).tolist())

if __name__ == "__main__":
    main()
