"""Demo: extract acronym definitions from a short technical paragraph."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from acronym_extractor import extract_acronyms

TEXT = (
    "The National Aeronautics and Space Administration (NASA) launched the "
    "telescope. It exposes an application programming interface (API) for "
    "researchers. The CPU (central processing unit) runs the queries. "
    "The World Health Organization (WHO) published guidance (see Figure 1). "
    "NASA later updated the API."
)


def main():
    print("Acronym extractor demo")
    print("======================")
    pairs = extract_acronyms(TEXT)
    for pair in pairs:
        print(f"  {pair.acronym:<6} = {pair.definition}")
    print(f"\nExtracted {len(pairs)} acronym-definition pairs")


if __name__ == "__main__":
    main()
