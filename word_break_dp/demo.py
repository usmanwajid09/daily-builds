"""Demo: segmenting strings against a small dictionary."""
from word_break_dp import can_break, count_segmentations, all_segmentations, min_word_segmentation

def main():
    words = {"cat", "cats", "and", "sand", "dog", "leet", "code",
             "apple", "pen", "pine", "pineapple"}
    for s in ("leetcode", "catsanddog", "pineapplepenapple", "catsandog"):
        print(f"{s!r}: can_break={can_break(s, words)} "
              f"count={count_segmentations(s, words)} "
              f"fewest={min_word_segmentation(s, words)}")
    print("all segmentations of 'catsanddog':",
          all_segmentations("catsanddog", words))
    print(f"Headline: 'catsanddog' has {count_segmentations('catsanddog', words)} "
          f"segmentations, fewest-words = {min_word_segmentation('catsanddog', words)}")

if __name__ == "__main__":
    main()
