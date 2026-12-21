"""Demo: base85 known vectors and round-trip."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from base85_codec.base85_codec import decode, encode


def main():
    for data in (b"f", b"fo", b"foo", b"foob", b"foobar", b"hello world"):
        encoded = encode(data)
        print(f"{data!r:16} -> {encoded!r:20} round-trip ok: {decode(encoded) == data}")
    data = bytes(range(256)) * 4
    print(f"all byte values x4: {len(data)}B -> {len(encode(data))} chars, "
          f"round-trip ok: {decode(encode(data)) == data}")


if __name__ == "__main__":
    main()
