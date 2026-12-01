"""Demo: run a scripted conversation through the rule-based chatbot.

Shows greeting, name capture and recall (the bot's slot memory),
weather small-talk, help, the fallback reply, and goodbye.
"""

import os
import sys

# Allow running as a plain script (`python chatbot_rule_based/demo.py`):
# make the repo root importable so `chatbot_rule_based` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chatbot_rule_based.model import DEMO_SCRIPT, RuleBasedChatbot


def main():
    bot = RuleBasedChatbot(bot_name="Marcus")
    for message in DEMO_SCRIPT:
        print(f"User: {message}")
        print(f"Bot:  {bot.respond(message)}")
    print(f"(turns: {bot.context['turns']}, "
          f"remembered name: {bot.user_name})")
    return bot


if __name__ == "__main__":
    main()
