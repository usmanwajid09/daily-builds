"""Demo: Count-Min frequency estimates on a skewed word stream."""

import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cm_sketch_counter.cm_sketch_counter import CountMinSketch


def main():
    rng = random.Random(3)
    words = [f"word-{i}" for i in range(200)]
    stream = [rng.choices(words, weights=[1 / (i + 1) for i in range(200)])[0]
              for _ in range(20_000)]
    truth = Counter(stream)
    sketch = CountMinSketch.from_error_bounds(epsilon=0.001, delta=0.01)
    sketch.add_many(stream)
    print(f"N={sketch.total} table={sketch.depth}x{sketch.width} "
          f"error bound=+{sketch.error_bound():.0f}")
    for word, true_count in truth.most_common(5):
        print(f"{word}: true={true_count} estimate={sketch.estimate(word)}")
    rare = "word-199"
    print(f"{rare}: true={truth[rare]} estimate={sketch.estimate(rare)} "
          f"unseen estimate={sketch.estimate('never-seen')}")


if __name__ == "__main__":
    main()
