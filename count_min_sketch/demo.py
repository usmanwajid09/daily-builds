"""Demo: Count-Min Sketch on a skewed word stream."""

import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from count_min_sketch.count_min_sketch import CountMinSketch


def main():
    rng = random.Random(42)
    words = [f"word_{i}" for i in range(500)]
    weights = [1.0 / (i + 1) for i in range(500)]  # Zipf-like skew
    stream = rng.choices(words, weights=weights, k=50_000)
    truth = Counter(stream)

    sketch = CountMinSketch.from_error(epsilon=0.001, delta=0.01, seed=7)
    for word in stream:
        sketch.update(word)

    print(f"stream={len(stream)} distinct={len(truth)} sketch={sketch!r} "
          f"counters={sketch.width * sketch.depth}")
    worst = 0
    for word, true_count in truth.most_common(8):
        est = sketch.estimate(word)
        worst = max(worst, est - true_count)
        print(f"{word:<10} true={true_count:<6} estimate={est:<6} "
              f"over={est - true_count}")
    max_over = max(sketch.estimate(w) - c for w, c in truth.items())
    print(f"max overestimate over all words: {max_over} "
          f"(epsilon*total bound = {0.001 * len(stream):.0f})")
    print(f"unseen 'word_9999' estimate: {sketch.estimate('word_9999')}")


if __name__ == "__main__":
    main()
