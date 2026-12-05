# ELIZA Chatbot

An ELIZA-style reflective chatbot built from scratch with the Python
standard library only — no NLP libraries, no models.

## What it does

- Matches what you type against regex **pattern/response rules**, ranked
  so more specific keywords win (e.g. `I feel sad` beats a generic
  `I feel ...`, and `my mother` beats a generic work/school rule).
- **Reflects pronouns** back at you: `I` ↔ `you`, `my` ↔ `your`,
  `me` ↔ `you`, `am` ↔ `are`, and more — so "I am tired of studying"
  becomes a question about *you* being tired.
- **Remembers topics**: nouns you mention (e.g. `mother`, `exams`,
  `sleep`) are stored, and the bot can refer back to them later
  ("Earlier you mentioned exams. How is that going?").
- Validates input: empty input raises `ValueError`, non-string input
  raises `TypeError`.

There are 18 rules covering greetings, feelings (sad / happy / angry /
tired / anxious / general), family, work/school, "I need", "I am",
"I can't", "why" questions, "I think", "I want", yes/no answers,
goodbyes, and a fallback ("Please go on.", "Tell me more about that.", ...).

## How it works

`Chatbot.respond(text)`:

1. Validates the input.
2. Records interesting nouns from the text in `bot.memory`.
3. Occasionally (after a few turns) refers back to an earlier topic.
4. Otherwise scans `RULES` top to bottom, takes the first regex match,
   picks a random response template, and fills `{0}` with the reflected
   capture group.

`run_scripted_conversation(lines, seed=...)` runs a list of user lines
through a fresh bot and returns `[(user, bot_reply), ...]` pairs.

## How to run

```bash
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m eliza_chatbot.demo
# or, from anywhere:
~/workspace/db-venv/bin/python eliza_chatbot/demo.py
```

Run the tests:

```bash
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m pytest tests/test_eliza_chatbot.py -v
```

## Example output

```
You: Hello
ELIZA: Hello! How are you feeling today?

You: I feel sad today
ELIZA: I'm sorry you feel sad. What do you think is making you feel sad?

You: My mother is worried about my exams
ELIZA: What is your relationship with your mother like?

You: I need more sleep
ELIZA: Would getting more sleep really help you?

You: I am tired of studying
ELIZA: Earlier you mentioned studying. How is that going?

You: Why do I feel this way?
ELIZA: Why do you think you feel this way?

You: Yes, I think so
ELIZA: What makes you think so?

You: Goodbye
ELIZA: Goodbye. It was nice talking to you. Take care!

--- memory check ---
Topics remembered: worried, studying
ELIZA: Earlier you mentioned studying. How is that going?
```
