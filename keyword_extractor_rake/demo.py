"""Demo: extract RAKE keywords from a short paragraph."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from keyword_extractor_rake.rake import RakeKeywordExtractor

TEXT = (
    "Compatibility of systems of linear constraints over the set of natural "
    "numbers. Criteria of compatibility of a system of linear Diophantine "
    "equations, strict inequations, and nonstrict inequations are considered. "
    "Upper bounds for components of a minimal set of solutions and algorithms "
    "of construction of minimal generating sets of solutions for all types "
    "of systems are given."
)


def main():
    results = RakeKeywordExtractor().extract(TEXT, top_k=5)
    print("top RAKE keywords:")
    for rank, (phrase, score) in enumerate(results, 1):
        print(f"  {rank}. {phrase} (score {score:.2f})")
    return results


if __name__ == "__main__":
    main()
