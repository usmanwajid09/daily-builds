"""Demo: ribbon filter overhead vs false-positive rate."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ribbon_filter.ribbon_filter import RibbonFilter


def main():
    keys = [f"user-{i}" for i in range(5000)]
    probes = [f"guest-{i}" for i in range(20000)]
    for bits, overhead in ((8, 0.10), (12, 0.10), (8, 0.03)):
        filt = RibbonFilter(
            keys, fingerprint_bits=bits, width=64, overhead=overhead
        )
        false_negatives = sum(k not in filt for k in keys)
        false_positives = sum(k in filt for k in probes)
        print(
            f"fingerprint_bits={bits:2d}  overhead={overhead:.2f}  "
            f"slots={filt.size}  bits/item={filt.bits_per_item:.2f}  "
            f"false_negatives={false_negatives}  "
            f"false_positives={false_positives}/20000 "
            f"(expected ~{20000 * filt.expected_false_positive_rate:.1f})"
        )


if __name__ == "__main__":
    main()
