"""Demo: add words, review with SM-2 scheduling, list what is due."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vocabulary_api.app import create_app


def main():
    client = create_app().test_client()

    words = [
        ("serendipity", "a pleasant surprise", "Finding money in an old coat."),
        ("hola", "hello", "Hola, amigo!"),
        ("meraki", "doing something with soul", ""),
    ]
    for text, translation, example in words:
        word = client.post("/words", json={
            "word": text, "translation": translation,
            "example": example,
            "language": "es" if text == "hola" else "en",
        }).get_json()
        print(f"Added word #{word['id']}: {word['word']} -> {word['translation']} "
              f"(ease {word['ease_factor']}, next review {word['next_review']})")

    first = client.post("/words/1/review", json={"quality": 5}).get_json()
    print(f"Reviewed 'serendipity' quality 5: repetitions {first['repetitions']}, "
          f"interval {first['interval_days']} day, next review {first['next_review']}")
    second = client.post("/words/1/review", json={"quality": 5}).get_json()
    print(f"Reviewed 'serendipity' quality 5 again: repetitions {second['repetitions']}, "
          f"interval {second['interval_days']} days, ease {second['ease_factor']}")

    failed = client.post("/words/2/review", json={"quality": 2}).get_json()
    print(f"Reviewed 'hola' quality 2: repetitions reset to {failed['repetitions']}, "
          f"interval {failed['interval_days']} day, ease {failed['ease_factor']}")

    due = client.get("/words/due").get_json()
    print(f"Due for review now: {len(due)} words "
          f"({', '.join(w['word'] for w in due)})")

    stats = client.get("/stats").get_json()
    print(f"Stats: {stats['total_words']} words, {stats['due_words']} due, "
          f"{stats['reviewed_words']} reviewed, {stats['mastered_words']} mastered")


if __name__ == "__main__":
    main()
