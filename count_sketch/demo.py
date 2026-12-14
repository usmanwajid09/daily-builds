"""Estimates word frequencies in a skewed stream with a tiny sketch."""
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from count_sketch.count_sketch import CountSketch


def main():
    rng = np.random.default_rng(42)
    vocab = [f"word_{i}" for i in range(500)]
    # Zipf-like stream: a few words dominate.
    probs = 1.0 / (np.arange(1, 501) ** 1.1)
    probs /= probs.sum()
    stream = rng.choice(vocab, size=50_000, p=probs)
    truth = Counter(stream)

    sketch = CountSketch(width=2048, depth=5, seed=0)
    sketch.update_many(stream)

    print(f"Count Sketch: 50,000 tokens, 500 distinct words, "
          f"table {sketch.depth}x{sketch.width}")
    print("  top-5 heavy hitters (estimate vs true):")
    for key, est in sketch.heavy_hitters(top_k=5):
        print(f"    {key:10s} est={est:8.0f}  true={truth[key]}")
    errors = [abs(sketch.estimate(w) - truth[w]) for w in vocab]
    print(f"  mean absolute error over all words: {np.mean(errors):.1f}")


if __name__ == "__main__":
    main()
