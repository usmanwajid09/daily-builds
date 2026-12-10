"""Demo: Jaro / Jaro-Winkler on classic and name-matching examples."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jaro_winkler_similarity.jaro_winkler import best_match, jaro, jaro_winkler

PAIRS = [("MARTHA", "MARHTA"), ("DWAYNE", "DUANE"), ("DIXON", "DICKSONX"),
         ("usman", "usmann"), ("lahore", "karachi")]
NAMES = ["Usman Wajid", "Usman Ahmed", "Hassan Wajid", "Fatima Noor"]


def main():
    for a, b in PAIRS:
        print(f"  {a:<8} vs {b:<9} jaro {jaro(a, b):.4f}  "
              f"jaro-winkler {jaro_winkler(a, b):.4f}")
    match, score = best_match("Usman Wajd", NAMES)
    print(f"best match for 'Usman Wajd': {match!r} ({score:.4f})")
    return score


if __name__ == "__main__":
    main()
