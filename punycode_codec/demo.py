"""Demo: punycode labels from several scripts, with round-trip."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from punycode_codec.punycode_codec import decode, encode


def main():
    for label in ("münchen", "bücher", "日本語", "mañana", "example"):
        encoded = encode(label)
        print(f"{label:10} -> {encoded:22} round-trip ok: {decode(encoded) == label}")


if __name__ == "__main__":
    main()
