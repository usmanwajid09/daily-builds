# chatbot_rule_based

A small rule-based chatbot with intent patterns and slot memory.
Intents are matched with regular expressions, in priority order:
name capture ("my name is ..."), name recall ("what is my name?"),
greeting, weather small-talk, help, goodbye, and a fallback reply
for anything unmatched. The bot remembers the user's name and its
turn count, so later replies can use the stored slot.

## Usage

```python
from chatbot_rule_based.model import RuleBasedChatbot

bot = RuleBasedChatbot(bot_name="Marcus")
print(bot.respond("Hello!"))
print(bot.respond("My name is Usman"))
print(bot.respond("What is my name?"))  # "Your name is Usman."
```

`respond()` raises `TypeError` for a non-string message and
`ValueError` for an empty one.

## Demo

```bash
python chatbot_rule_based/demo.py
```

Example output:

```
User: Hello!
Bot:  Hello! I'm Marcus, a small rule-based chatbot. Type 'help' to see what I can do.
User: My name is Usman
Bot:  Nice to meet you, Usman! I will remember your name from now on.
User: What is my name?
Bot:  Your name is Usman.
User: How is the weather today?
Bot:  I can't check live weather — I have no internet — but I hope it is sunny where you are! Ask me 'help' to see what I can actually do.
User: help
Bot:  I can: greet you, remember your name ('my name is ...'), recall it ('what is my name?'), chat about the weather, and say goodbye. Anything else gets my fallback reply.
User: Tell me a joke about cats
Bot:  I'm not sure I follow — I only understand greetings, names, weather small-talk and 'help'. Try 'help' to see what I can do.
User: Goodbye
Bot:  Goodbye, Usman! It was nice chatting with you.
(turns: 7, remembered name: Usman)
```

## Tests

```bash
python -m pytest tests/test_chatbot_rule_based.py -q
```

12 tests: greeting, name capture and recall, weather small-talk,
help, goodbye, the fallback reply, turn counting, the full demo
script, and input validation.
