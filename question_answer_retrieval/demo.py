"""Demo: answer three questions with TF-IDF retrieval over the FAQ corpus.

Prints the top-ranked answer and its cosine similarity score for each
question, showing that the right FAQ entry wins each time.
"""

import os
import sys

# Allow running as a plain script (`python question_answer_retrieval/demo.py`):
# make the repo root importable so `question_answer_retrieval` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from question_answer_retrieval.model import DEMO_QUESTIONS, RetrievalQA


def main():
    qa = RetrievalQA()
    print(f"FAQ corpus: {qa.num_docs} entries")
    for question in DEMO_QUESTIONS:
        results = qa.answer(question, top_n=1)
        print(f'Q: {question}')
        if results:
            faq_question, answer, score = results[0]
            print(f"  matched: {faq_question} (score {score:.4f})")
            print(f"  A: {answer}")
        else:
            print("  no matching FAQ entry found")
    return qa


if __name__ == "__main__":
    main()
