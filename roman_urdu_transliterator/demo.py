"""Demo: transliterate Roman Urdu <-> Urdu script, both ways.

Shows single-word transliterations in each direction, then a full
sentence converted Roman Urdu -> Urdu script and back again.
"""

import os
import sys

# Allow running as a plain script
# (`python roman_urdu_transliterator/demo.py`): make the repo root
# importable so `roman_urdu_transliterator` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roman_urdu_transliterator.model import roman_to_urdu, urdu_to_roman

ROMAN_WORDS = ["salam", "dost", "shukriya", "mohabbat", "zindagi"]
URDU_WORDS = ["سلام", "دوست", "شکریہ", "محبت", "زندگی"]
ROMAN_SENTENCE = "salam dost, kaisa hai tumhara din?"
URDU_SENTENCE = "سلام دوست، کیسا ہے تمہارا دن؟"


def main():
    print("Roman Urdu -> Urdu script:")
    for word in ROMAN_WORDS:
        print(f"  {word:<10} -> {roman_to_urdu(word)}")
    print("Urdu script -> Roman Urdu:")
    for word in URDU_WORDS:
        print(f"  {word:<10} -> {urdu_to_roman(word)}")
    converted = roman_to_urdu(ROMAN_SENTENCE)
    back = urdu_to_roman(URDU_SENTENCE)
    print(f"sentence: {ROMAN_SENTENCE!r}")
    print(f"  -> Urdu:  {converted!r}")
    print(f"sentence: {URDU_SENTENCE!r}")
    print(f"  -> Roman: {back!r}")
    print(f"round-trip exact: {urdu_to_roman(converted) == ROMAN_SENTENCE}")
    return converted


if __name__ == "__main__":
    main()
