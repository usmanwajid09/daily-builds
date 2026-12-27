try:
    from .rabin_karp_search import multi_pattern_search, search_with_stats
except ImportError:
    from rabin_karp_search import multi_pattern_search, search_with_stats

if __name__ == "__main__":
    text = "the quick brown fox jumps over the lazy dog, the fox runs"
    result = search_with_stats(text, "the")
    print(f"text: {text!r}")
    print(f"'the' occurrences: {result.occurrences} (spurious hits: {result.spurious_hits})")
    print("multi-pattern:", multi_pattern_search(text, ["fox", "dog", "cat"]))
