"""Demo: train WordPiece on a small corpus, tokenize and detokenize."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wordpiece_tokenizer.wordpiece_tokenizer import WordPieceTokenizer

CORPUS = [
    "the cat sat on the mat",
    "the dog sat on the log",
    "cats and dogs are animals",
    "the animals are running and jumping",
    "running cats jump over sleeping dogs",
    "she sells sea shells by the sea shore",
    "tokenization splits words into subword tokens",
    "subword tokenizers handle unknown words gracefully",
] * 20


def main():
    tokenizer = WordPieceTokenizer.train(CORPUS, vocab_size=120)
    print(f"vocab size: {len(tokenizer)} "
          f"after {len(tokenizer.merges)} merges")
    print("first merges:", [merged for _pair, merged
                            in tokenizer.merges[:8]])
    for text in ["the cats are running",
                 "tokenization handles unknownwords",
                 "she sells shells",
                 "xyzzy plugh"]:
        tokens = tokenizer.tokenize(text)
        ids = tokenizer.encode(text)
        print(f"{text!r} -> {tokens} -> {ids} -> "
              f"{tokenizer.decode(ids)!r}")


if __name__ == "__main__":
    main()
