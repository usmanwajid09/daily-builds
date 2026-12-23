"""Demo: braille encode/decode, Unicode block and ASCII dot rendering."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from braille_codec.braille_codec import (
    decode,
    decode_unicode,
    encode,
    encode_unicode,
    render_ascii,
)


def main():
    for text in ("hello", "Hello, World!", "Room 101", "3a or 3b?"):
        cells = encode(text)
        uni = encode_unicode(text)
        print(f"{text!r:16} -> {uni}  ({len(cells)} cells)  "
              f"round-trip ok: {decode(cells) == text == decode_unicode(uni)}")
    print("\n'Hi 42' as dot patterns (o = raised dot):")
    print(render_ascii("Hi 42"))


if __name__ == "__main__":
    main()
