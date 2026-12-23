"""Demo: Morse encode/decode, prosigns, and timing at 20 WPM."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morse_code_codec.morse_code_codec import (
    decode,
    encode,
    signal_durations,
    total_duration_ms,
    unit_ms,
)


def main():
    for text in ("SOS", "HELLO WORLD", "CQ DE USMAN 599", "<SOS>"):
        morse = encode(text)
        print(f"{text:18} -> {morse:44} round-trip ok: "
              f"{decode(morse) == text}")
    print(f"unit at 20 WPM: {unit_ms(20):.0f} ms")
    runs = signal_durations("PARIS", wpm=20)
    print(f"'PARIS' at 20 WPM: {len(runs)} on/off runs, "
          f"total {total_duration_ms('PARIS', 20):.0f} ms "
          f"(PARIS = 50 units incl. word gap)")


if __name__ == "__main__":
    main()
