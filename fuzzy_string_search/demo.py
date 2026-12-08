"""Demo: fuzzy-search city names with typos."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fuzzy_string_search.fuzzy_search import CITIES, FuzzySearcher


def main():
    searcher = FuzzySearcher(CITIES)
    for query in ("Lahor", "Karachii", "Islamabd"):
        results = searcher.search(query, threshold=0.5, top_k=3)
        print(f'query "{query}": ' +
              ", ".join(f"{name} ({score:.3f})" for name, score in results))
    return searcher.search("Lahor", top_k=3)


if __name__ == "__main__":
    main()
