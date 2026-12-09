"""Demo: Jaccard search (tokens and bigrams) over a small corpus."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jaccard_similarity_search.jaccard_search import CORPUS, JaccardIndex

QUERY = "python programming and data analysis"


def main():
    index = JaccardIndex(CORPUS)
    print(f"corpus: {len(index)} documents")
    print(f'query: "{QUERY}"')
    for rank, (doc_id, score) in enumerate(index.search(QUERY, top_k=3), 1):
        print(f"  {rank}. {doc_id:<14} jaccard {score:.4f}")
    bigram = JaccardIndex(CORPUS, shingle_size=2)
    print("bigram search 'data science':", bigram.search("data science"))
    print("similar to cats:", index.similar_to("cats", top_k=2))
    return index.search(QUERY, top_k=3)


if __name__ == "__main__":
    main()
