"""Demo: rank the built-in corpus with BM25 for a sample query.

Builds a BM25 index over the 8-document corpus and prints the top 3
documents for the query "python programming language", with scores.
A second query ("cats sleep") is shown as well.
"""

import os
import sys

# Allow running as a plain script (`python bm25_search/demo.py`):
# make the repo root importable so `bm25_search` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bm25_search.model import BM25Index, CORPUS

QUERY = "python programming language"
SECOND_QUERY = "cats sleep"


def main():
    index = BM25Index(CORPUS)
    print(f"corpus: {index.num_docs} documents, "
          f"avg length {index.avg_len:.1f} tokens")
    for query in (QUERY, SECOND_QUERY):
        print(f'query:  "{query}"')
        for rank, (doc_id, score) in enumerate(index.search(query, top_n=3), 1):
            print(f"  {rank}. {doc_id:<14} score {score:.4f}")
    return index.search(QUERY, top_n=3)


if __name__ == "__main__":
    main()
