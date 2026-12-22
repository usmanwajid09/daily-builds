"""Demo: quoted-printable escapes, soft breaks, round-trip."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quoted_printable_codec.quoted_printable_codec import decode, encode


def main():
    samples = [
        b"hello world",
        "café — naïve résumé".encode("utf-8"),
        b"equals = sign and trailing spaces   \nnext line",
        b"word " * 30,  # long line: soft breaks keep it <= 76 cols
    ]
    for data in samples:
        encoded = encode(data)
        longest = max(len(line) for line in encoded.split(b"\n"))
        print(f"{data[:40]!r} -> {encoded[:60]!r} "
              f"max line {longest}, round-trip ok: {decode(encoded) == data}")
    data = bytes(range(256)) * 3
    print(f"all byte values x3: round-trip ok: {decode(encode(data)) == data}")


if __name__ == "__main__":
    main()
