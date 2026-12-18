"""Demo: Morton filter insert / count / delete at moderate load."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morton_filter.morton_filter import MortonFilter


def main():
    filt = MortonFilter(capacity=2048, fingerprint_bits=12)
    keys = [f"session-{i}" for i in range(1400)]
    inserted = sum(filt.insert(k) for k in keys)
    # Insert the first 100 keys twice more: counters should read 3.
    for k in keys[:100]:
        filt.insert(k)
        filt.insert(k)
    found = sum(k in filt for k in keys)
    counted_three = sum(filt.count(k) == 3 for k in keys[:100])
    probes = [f"other-{i}" for i in range(10000)]
    false_positives = sum(k in filt for k in probes)
    print(
        f"inserted={inserted}/1400  found={found}/1400  "
        f"load={filt.load_factor:.2f}  bits/slot={filt.bits_per_slot}"
    )
    print(
        f"count==3 for {counted_three}/100 triple-inserted keys  "
        f"false_positives={false_positives}/10000"
    )
    # Delete every even key once; odds must all survive.
    for k in keys[::2]:
        filt.delete(k)
    print(
        f"after deleting evens once: evens present="
        f"{sum(k in filt for k in keys[::2])}/700 (the 50 triple-inserted "
        f"evens remain, count 2), odds present="
        f"{sum(k in filt for k in keys[1::2])}/700"
    )


if __name__ == "__main__":
    main()
