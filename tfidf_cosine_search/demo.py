"""Demo: TF-IDF cosine search over the built-in corpus."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tfidf_cosine_search.tfidf_search import CORPUS, TfidfIndex


def main():
    index = TfidfIndex(CORPUS)
    index.add_document("ml", "Machine learning models learn patterns from data")
    print(f"index: {index.num_docs} documents, vocabulary {len(index.vocabulary)} terms")
    for query in ("python programming", "cats sleep", "learning from data"):
        results = index.search(query, top_k=3)
        print(f'query "{query}": ' +
              ", ".join(f"{d} ({s:.3f})" for d, s in results))
    return index.search("python programming", top_k=3)


if __name__ == "__main__":
    main()
