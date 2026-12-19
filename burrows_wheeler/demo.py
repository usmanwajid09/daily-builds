"""Demo: BWT of 'banana', round-trip, and run clustering."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from burrows_wheeler.burrows_wheeler import analyze, bwt, inverse_bwt, rotations


def main():
    text = "banana"
    print(f"text = {text!r}, sorted rotations of {text + '$'!r}:")
    for row in rotations(text):
        print(f"  {row}")
    transformed = bwt(text)
    print(f"BWT (last column) = {transformed!r}")
    print(f"inverse round-trip: {inverse_bwt(transformed)!r} "
          f"(match: {inverse_bwt(transformed) == text})")

    repetitive = "the cat sat on the mat; the cat sat again"
    result = analyze(repetitive)
    print(f"\n{repetitive!r}")
    print(f"BWT = {result['transformed']!r}")
    print(f"runs before: {result['runs_before']}, after BWT: "
          f"{result['runs_after']} (fewer runs = easier to compress)")
    print(f"round-trip ok: {result['round_trip_ok']}")


if __name__ == "__main__":
    main()
