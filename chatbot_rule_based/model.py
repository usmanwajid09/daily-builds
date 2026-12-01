"""A small rule-based chatbot with intent patterns and slot memory.

Intents are matched with regular expressions, in priority order:
name capture ("my name is ..."), name recall ("what is my name?"),
greeting, weather small-talk, help, goodbye, and a fallback for
anything unmatched. The bot remembers the user's name and how many
turns have passed, so later replies can use the stored slot.
"""

import re

__all__ = ["RuleBasedChatbot", "DEMO_SCRIPT"]

_NAME_RE = re.compile(r"\bmy name is ([a-z][a-z ]*?)(?:[.!?]|$)", re.IGNORECASE)
_NAME_RECALL_RE = re.compile(r"\bwhat(?:'s| is) my name\b", re.IGNORECASE)
_GREETING_RE = re.compile(
    r"\b(hi|hello|hey|good (morning|afternoon|evening))\b", re.IGNORECASE
)
_GOODBYE_RE = re.compile(r"\b(bye|goodbye|see you|good night)\b", re.IGNORECASE)

DEMO_SCRIPT = [
    "Hello!",
    "My name is Usman",
    "What is my name?",
    "How is the weather today?",
    "help",
    "Tell me a joke about cats",
    "Goodbye",
]


class RuleBasedChatbot:
    """A rule-based chatbot that remembers the user's name."""

    def __init__(self, bot_name="Marcus"):
        if not isinstance(bot_name, str) or not bot_name.strip():
            raise ValueError("bot_name must be a non-empty string")
        self.bot_name = bot_name.strip()
        self.context = {"user_name": None, "turns": 0}

    @property
    def user_name(self):
        """The name the user gave, or None if not yet known."""
        return self.context["user_name"]

    def respond(self, message):
        """Return the bot's reply to *message*.

        Raises:
            TypeError: if *message* is not a string.
            ValueError: if *message* is empty or only whitespace.
        """
        if not isinstance(message, str):
            raise TypeError("message must be a string")
        text = message.strip()
        if not text:
            raise ValueError("message must not be empty")
        self.context["turns"] += 1
        name = self.context["user_name"]

        match = _NAME_RE.search(text)
        if match:
            given = match.group(1).strip().title()
            self.context["user_name"] = given
            return (f"Nice to meet you, {given}! I will remember your "
                    f"name from now on.")

        if _NAME_RECALL_RE.search(text):
            if name:
                return f"Your name is {name}."
            return ("I don't know your name yet — tell me with "
                    "'my name is ...' and I will remember it.")

        if _GREETING_RE.search(text):
            who = f", {name}" if name else ""
            return (f"Hello{who}! I'm {self.bot_name}, a small rule-based "
                    f"chatbot. Type 'help' to see what I can do.")

        if "weather" in text.lower():
            return ("I can't check live weather — I have no internet — "
                    "but I hope it is sunny where you are! Ask me 'help' "
                    "to see what I can actually do.")

        if re.search(r"\bhelp\b", text, re.IGNORECASE):
            return ("I can: greet you, remember your name ('my name is "
                    "...'), recall it ('what is my name?'), chat about "
                    "the weather, and say goodbye. Anything else gets "
                    "my fallback reply.")

        if _GOODBYE_RE.search(text):
            who = f", {name}" if name else ""
            return f"Goodbye{who}! It was nice chatting with you."

        return ("I'm not sure I follow — I only understand greetings, "
                "names, weather small-talk and 'help'. Try 'help' to see "
                "what I can do.")
