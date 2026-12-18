"""Demo: Golomb-coded set bits/item vs false-positive rate."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from golomb_coded_set.golomb_coded_set import GolombCodedSet


def main():
    keys = [f"tx-{i}" for i in range(2000)]
    probes = [f"other-{i}" for i in range(2000)]
    for p in (8, 10, 12):
        gcs = GolombCodedSet(keys, p=p)
        false_negatives = sum(k not in gcs for k in keys)
        false_positives = sum(k in gcs for k in probes)
        print(
            f"p={p:2d}  encoded_bytes={len(gcs.to_bytes())}  "
            f"bits/item={gcs.bits_per_item:.2f}  "
            f"false_negatives={false_negatives}  "
            f"false_positives={false_positives}/2000 "
            f"(expected ~{2000 * gcs.expected_false_positive_rate:.1f})"
        )


if __name__ == "__main__":
    main()
