"""Demo: Aho-Corasick search for keywords in a sentence."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aho_corasick_search.aho_corasick import AhoCorasick

PATTERNS = ["python", "data", "machine learning", "learning", "ai"]
TEXT = "python and data power machine learning and ai tools"


def main():
    searcher = AhoCorasick(PATTERNS)
    print(f"text: {TEXT!r}")
    for pattern, start, end in searcher.find_all(TEXT):
        print(f"  {pattern!r:<20} [{start}:{end}]")
    print("counts:", searcher.count(TEXT))
    classic = AhoCorasick(["he", "she", "hers", "his"])
    print("ushers:", classic.find_all("ushers"))
    return searcher.find_all(TEXT)


if __name__ == "__main__":
    main()
