"""Shows the RBF kernel error shrinking as random features are added."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from random_kitchen_sinks.random_kitchen_sinks import RandomKitchenSinks


def main():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 5))

    print("Random Kitchen Sinks (random Fourier features), 200 points, 5 features")
    for d in (16, 64, 256, 1024):
        model = RandomKitchenSinks(n_components=d, random_state=0).fit(X)
        print(f"  features={d:5d}  relative kernel error="
              f"{model.kernel_error(X):.4f}")


if __name__ == "__main__":
    main()
