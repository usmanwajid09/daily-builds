"""Demo for the ELIZA-style chatbot.

Runs a short scripted conversation and prints each exchange,
including one where the bot refers back to an earlier topic.
Run from anywhere:  python demo.py
"""

import os
import sys

# Make the repo root importable no matter where this script is run from.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eliza_chatbot.eliza import Chatbot


def main():
    bot = Chatbot(seed=42)
    lines = [
        "Hello",
        "I feel sad today",
        "My mother is worried about my exams",
        "I need more sleep",
        "I am tired of studying",
        "Why do I feel this way?",
        "Yes, I think so",
        "Goodbye",
    ]
    print("ELIZA chatbot — type 'bye' to quit (scripted demo)\n")
    for line in lines:
        print("You: %s" % line)
        print("ELIZA: %s" % bot.respond(line))
        print()

    # Memory recall: the bot refers back to a topic from earlier.
    recalled = bot.recall()
    print("--- memory check ---")
    print("Topics remembered: %s" % ", ".join(bot.memory))
    print("ELIZA: %s" % recalled)


if __name__ == "__main__":
    main()
