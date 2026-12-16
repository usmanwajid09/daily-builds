"""Demo: Morris / Morris+ / Morris++ accuracy at n = 100,000."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morris_counter.morris_counter import (
    MorrisCounter,
    MorrisPlusCounter,
    MorrisPlusPlusCounter,
)

N = 100_000


def main():
    single = MorrisCounter(seed=1).increment(N)
    plus = MorrisPlusCounter(m=100, seed=1).increment(N)
    plusplus = MorrisPlusPlusCounter(s=25, t=21, seed=1).increment(N)
    print(f"true count n={N}")
    print(f"Morris    state X={single.state} (log2 n ~ 16.6) estimate={single.estimate():,.0f}")
    print(f"Morris+   m=100 averaged          estimate={plus.estimate():,.0f} "
          f"error={abs(plus.estimate() - N) / N:.1%}")
    print(f"Morris++  median of 21 groups     estimate={plusplus.estimate():,.0f} "
          f"error={abs(plusplus.estimate() - N) / N:.1%}")


if __name__ == "__main__":
    main()
