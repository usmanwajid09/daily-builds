"""Demo: solve a few Wordle targets and print each guess + feedback.

Run from anywhere:
    python demo.py            (from inside wordle_solver/)
    python wordle_solver/demo.py   (from the repo root)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wordle_solver.solver import WORD_LIST, compute_feedback, solve  # noqa: E402


def main():
    print(f"Word list size: {len(WORD_LIST)} words")
    targets = ["house", "light", "world"]
    for target in targets:
        history = solve(target)
        print(f"\nTarget: {target}")
        for guess in history:
            print(f"  {guess} -> {compute_feedback(guess, target)}")
        print(f"Solved '{target}' in {len(history)} guess(es).")


if __name__ == "__main__":
    main()
