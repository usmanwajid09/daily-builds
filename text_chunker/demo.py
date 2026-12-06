"""Demo: noun-phrase chunking on a tagged sentence, plus raw text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from text_chunker import TextChunker, chunk_text, parse_tagged_text, simple_tag

TAGGED = [
    ("The", "DT"), ("quick", "JJ"), ("brown", "JJ"), ("fox", "NN"),
    ("jumps", "VBZ"), ("over", "IN"), ("the", "DT"), ("lazy", "JJ"),
    ("dog", "NN"),
]

RAW = "The quick brown fox jumps over the lazy dog"


def main():
    chunker = TextChunker()
    print("Noun-phrase chunker demo")
    print("========================")
    print()
    print("Tagged input:")
    print(" ", " ".join(f"{w}/{t}" for w, t in TAGGED))
    chunks = chunker.chunk(TAGGED)
    print(f"\nFound {len(chunks)} noun phrases:")
    for chunk in chunks:
        print(f"  {chunk.label} [{chunk.start}:{chunk.end}] {chunk.text!r}")
    print()
    print("Tree:")
    print(" ", chunker.to_tree(TAGGED, chunks))
    print()
    print("Same sentence as word/TAG text:")
    print(" ", chunk_text(" ".join(f"{w}/{t}" for w, t in TAGGED)))
    print()
    print("Raw text via the built-in heuristic tagger:")
    tagged = simple_tag(RAW.split())
    print(" ", " ".join(f"{w}/{t}" for w, t in tagged))
    print(" ", chunker.to_tree(tagged))


if __name__ == "__main__":
    main()
