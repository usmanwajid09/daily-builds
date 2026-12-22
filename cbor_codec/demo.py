"""Demo: RFC 8949 Appendix A vectors and a nested round-trip."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cbor_codec.cbor_codec import Tag, decode, encode


def main():
    for value in (0, 10, 1000, -1, -1000, "IETF", [1, 2, 3],
                  {"a": 1, "b": [2, 3]}, True, None, 3.14):
        encoded = encode(value)
        print(f"{value!r:24} -> {encoded.hex():24} "
              f"round-trip ok: {decode(encoded) == value}")
    tagged = Tag(1, 1363896240)  # epoch-based date/time
    print(f"{tagged!r} -> {encode(tagged).hex()} "
          f"round-trip ok: {decode(encode(tagged)) == tagged}")
    doc = {"name": "Usman", "scores": [9, 8, 10], "active": True,
           "blob": b"\x01\x02", "ratio": 0.5, "note": None}
    encoded = encode(doc)
    print(f"nested doc: {len(encoded)} bytes, "
          f"round-trip ok: {decode(encoded) == doc}")


if __name__ == "__main__":
    main()
