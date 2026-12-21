"""Demo: base58 known vectors and round-trip."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from base58_codec.base58_codec import decode, encode


def main():
    for data in (b"hello world", b"Hello World!", b"\x00\x00hello", b"a", b""):
        encoded = encode(data)
        print(f"{data!r:16} -> {encoded!r:18} round-trip ok: {decode(encoded) == data}")
    data = bytes(range(256))
    print(f"all byte values: {len(data)}B -> {len(encode(data))} chars, "
          f"round-trip ok: {decode(encode(data)) == data}")


if __name__ == "__main__":
    main()
