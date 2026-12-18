"""Demo: binary fuse filter space vs false-positive rate."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from binary_fuse_filter.binary_fuse_filter import BinaryFuseFilter


def main():
    keys = [f"user-{i}" for i in range(5000)]
    for bits in (8, 12, 16):
        filt = BinaryFuseFilter(keys, fingerprint_bits=bits)
        false_negatives = sum(k not in filt for k in keys)
        probes = [f"guest-{i}" for i in range(20000)]
        false_positives = sum(k in filt for k in probes)
        print(
            f"fingerprint_bits={bits:2d}  slots={filt.size}  "
            f"segments={filt.num_segments}x{filt.segment_length}  "
            f"bits/item={filt.bits_per_item:.2f}  "
            f"false_negatives={false_negatives}  "
            f"false_positives={false_positives}/20000 "
            f"(expected ~{20000 * filt.expected_false_positive_rate:.1f})"
        )


if __name__ == "__main__":
    main()
