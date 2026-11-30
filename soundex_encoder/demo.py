"""Demo: encode names with Soundex and find sound-alike matches.

Prints Soundex codes for a set of sample names, then searches a small
name list for names that sound like "Robert" and like "Smith".
"""

import os
import sys

# Allow running as a plain script (`python soundex_encoder/demo.py`):
# make the repo root importable so `soundex_encoder` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from soundex_encoder.model import encode, find_matches

SAMPLE_NAMES = ["Robert", "Rupert", "Smith", "Smyth", "Ashcraft", "Tymczak"]
NAME_LIST = [
    "Robert", "Rupert", "Roberto", "Alice", "Smith", "Smyth",
    "Schmidt", "Johnson", "Jackson", "Ashcraft", "Ashcroft",
]


def main():
    print("Soundex codes:")
    for name in SAMPLE_NAMES:
        print(f"  {name:<10} -> {encode(name)}")
    for query in ("Robert", "Smith"):
        matches = find_matches(query, NAME_LIST)
        names = ", ".join(name for name, _ in matches)
        print(f'matches for "{query}" ({encode(query)}): '
              f"{len(matches)} -> {names}")
    print(f'Robert ~ Rupert: {encode("Robert") == encode("Rupert")}')
    return find_matches("Robert", NAME_LIST)


if __name__ == "__main__":
    main()
