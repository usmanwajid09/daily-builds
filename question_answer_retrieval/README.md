# question_answer_retrieval

TF-IDF retrieval question answering over a built-in FAQ corpus of
8 entries (Python, numpy, machine learning, training a model, Git,
neural networks, missing data, overfitting). Each FAQ entry is turned
into a TF-IDF vector; a user question is vectorised the same way and
ranked against the entries by cosine similarity. The top answer is
returned with its score, so the caller can see how confident the
match is.

## Usage

```python
from question_answer_retrieval.model import RetrievalQA

qa = RetrievalQA()
print(qa.answer("How can I install numpy?", top_n=1))
# [('How do I install numpy?', "Install numpy with pip: run 'pip install numpy' ...", 0.8319)]
```

`answer()` returns a list of (faq_question, answer, score) tuples
sorted by descending score; entries scoring zero are omitted, so an
unrelated question returns an empty list. It raises `ValueError`
for a question with no searchable tokens or `top_n < 1`.

## Demo

```bash
python question_answer_retrieval/demo.py
```

Example output:

```
FAQ corpus: 8 entries
Q: What is Python used for?
  matched: What is Python? (score 0.4464)
  A: Python is a high-level programming language known for its clear syntax. It is widely used for web development, data science, automation, and machine learning.
Q: How can I install numpy?
  matched: How do I install numpy? (score 0.8319)
  A: Install numpy with pip: run 'pip install numpy' in your terminal. Then check it works with 'python -c "import numpy"'.
Q: What does overfitting mean?
  matched: What is overfitting? (score 0.4608)
  A: Overfitting is when a model memorises the training data instead of learning general patterns, so it performs well on training data but poorly on new, unseen data.
```

## Tests

```bash
python -m pytest tests/test_question_answer_retrieval.py -q
```

12 tests: tokenisation, correct top match for each demo question,
score ordering and range, `top_n` handling, unrelated questions,
and input validation.
