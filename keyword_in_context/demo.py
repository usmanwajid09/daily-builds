"""Demo: keyword in context on a few lines of Shakespeare."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keyword_in_context import Concordance

CORPUS = """To be, or not to be, that is the question
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune
Or to take arms against a sea of troubles
And by opposing end them. To die, to sleep
No more; and by a sleep to say we end
The heartache, and the thousand natural shocks
That flesh is heir to."""


def main():
    conc = Concordance(CORPUS)
    print("KWIC concordance for 'to' (window = 4 words each side)")
    print("=" * 60)
    for line in conc.concordance("to", window=4):
        print(line)
    print()
    print("Regex search for words starting with 's' (window = 2):")
    for hit in conc.search(r"\bs\w+", window=2, regex=True):
        print(f"  line {hit.line_no}: {hit}")
    print()
    print(f"Occurrences of 'to': {len(conc.search('to'))}")
    print(f"Occurrences of 'the': {len(conc.search('the'))}")


if __name__ == "__main__":
    main()
