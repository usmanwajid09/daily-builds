"""Demo: minimal perfect hash of a keyword table onto 0..n-1."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minimal_perfect_hash.minimal_perfect_hash import MinimalPerfectHash

KEYWORDS = [
    "def", "class", "return", "if", "elif", "else", "for", "while",
    "import", "from", "as", "with", "try", "except", "finally",
    "raise", "yield", "lambda", "pass", "break", "continue", "and",
    "or", "not", "in", "is", "None", "True", "False", "global",
    "nonlocal", "assert", "del", "async", "await",
]


def main():
    mph = MinimalPerfectHash(KEYWORDS)
    positions = sorted(mph.hash(k) for k in KEYWORDS)
    print(
        f"keywords={len(KEYWORDS)}  buckets={mph.num_buckets}  "
        f"max_displacement={mph.max_displacement}  "
        f"bits/item~{mph.bits_per_item:.2f}"
    )
    print(
        f"positions are exactly 0..{len(KEYWORDS) - 1}: "
        f"{positions == list(range(len(KEYWORDS)))}  "
        f"verify={mph.verify(KEYWORDS)}"
    )
    for keyword in KEYWORDS[:8]:
        print(f"  {keyword:<8} -> {mph.hash(keyword)}")

    big = [f"key-{i}" for i in range(5000)]
    big_mph = MinimalPerfectHash(big)
    print(
        f"large set: n=5000  buckets={big_mph.num_buckets}  "
        f"max_displacement={big_mph.max_displacement}  "
        f"bits/item~{big_mph.bits_per_item:.2f}  "
        f"bijective={big_mph.verify(big)}"
    )


if __name__ == "__main__":
    main()
