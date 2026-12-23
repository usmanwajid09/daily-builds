"""Demo: MessagePack spec examples and a nested round-trip."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from msgpack_codec.msgpack_codec import decode, encode


def main():
    for value in (0, 127, 128, -1, -33, 65536, "hello", b"\x01\x02",
                  [1, 2, 3], {"compact": True, "schema": 0},
                  None, False, 3.14):
        encoded = encode(value)
        print(f"{value!r:36} -> {encoded.hex():28} "
              f"round-trip ok: {decode(encoded) == value}")
    doc = {"name": "Usman", "scores": [9, 8, 10], "active": True,
           "blob": b"\x00\xff", "ratio": 0.5, "note": None}
    encoded = encode(doc)
    print(f"nested doc: {len(encoded)} bytes, "
          f"round-trip ok: {decode(encoded) == doc}")


if __name__ == "__main__":
    main()
