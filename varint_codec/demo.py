"""Demo: protobuf varint examples, zigzag, and a list round-trip."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from varint_codec.varint_codec import (
    decode_list,
    decode_signed,
    decode_unsigned,
    encode_list,
    encode_signed,
    encode_unsigned,
    encoded_length,
)


def main():
    # 300 is the classic protobuf docs example: AC 02.
    for value in (0, 1, 127, 128, 300, 16384, 2**32, 2**64 - 1):
        encoded = encode_unsigned(value)
        decoded, _ = decode_unsigned(encoded)
        print(f"unsigned {value:>20} -> {encoded.hex():22} "
              f"({encoded_length(value)}B) round-trip ok: {decoded == value}")
    for value in (0, -1, 1, -2, 2, -64, 64, -(2**63), 2**63 - 1):
        encoded = encode_signed(value)
        decoded, _ = decode_signed(encoded)
        print(f"signed   {value:>20} -> {encoded.hex():22} "
              f"round-trip ok: {decoded == value}")
    values = [3, 270, 86942, 0, 127, 128]
    blob = encode_list(values)
    print(f"list {values} -> {blob.hex()} "
          f"round-trip ok: {decode_list(blob) == values}")


if __name__ == "__main__":
    main()
