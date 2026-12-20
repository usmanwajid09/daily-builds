"""Demo: arithmetic coding beats 1 bit/symbol on skewed data."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arithmetic_coder.arithmetic_coder import ArithmeticCoder


def main():
    rng = random.Random(7)
    # 95% 'a', 5% 'b': entropy ~0.29 bits/symbol; Huffman needs 1.
    data = bytes(rng.choices([97, 98], weights=[95, 5], k=20_000))
    coder = ArithmeticCoder().fit(data)
    packed = coder.encode(data)
    print(f"skewed: original={len(data)}B packed={len(packed)}B "
          f"bits/symbol={8 * len(packed) / len(data):.3f} "
          f"entropy={coder.entropy():.3f}")
    print(f"round-trip ok: {coder.decode(packed) == data}")

    text = b"arithmetic coding squeezes text near its entropy limit " * 100
    coder2 = ArithmeticCoder().fit(text)
    packed2 = coder2.encode(text)
    print(f"text: original={len(text)}B packed={len(packed2)}B "
          f"ratio={len(packed2) / len(text):.3f} "
          f"round-trip ok: {coder2.decode(packed2) == text}")


if __name__ == "__main__":
    main()
