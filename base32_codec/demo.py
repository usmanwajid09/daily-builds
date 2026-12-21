"""Demo: RFC 4648 base32 test vectors and round-trip."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from base32_codec.base32_codec import decode, encode


def main():
    # RFC 4648 section 10 vectors.
    for data in (b"", b"f", b"fo", b"foo", b"foob", b"fooba", b"foobar"):
        encoded = encode(data)
        print(f"{data!r:10} -> {encoded!r:14} round-trip ok: {decode(encoded) == data}")
    data = bytes(range(256))
    print(f"all byte values: {len(data)}B -> {len(encode(data))} chars, "
          f"round-trip ok: {decode(encode(data)) == data}")


if __name__ == "__main__":
    main()
