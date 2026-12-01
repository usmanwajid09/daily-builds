"""Tests for chatbot_rule_based.model."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from chatbot_rule_based.model import DEMO_SCRIPT, RuleBasedChatbot


def _bot():
    return RuleBasedChatbot(bot_name="Marcus")


def test_greeting_replies_with_bot_name():
    reply = _bot().respond("Hello there!")
    assert "Hello" in reply
    assert "Marcus" in reply


def test_name_capture_and_recall():
    bot = _bot()
    reply = bot.respond("My name is Usman")
    assert "Usman" in reply
    assert bot.user_name == "Usman"
    assert bot.respond("What is my name?") == "Your name is Usman."


def test_name_recall_before_any_name():
    assert "don't know your name" in _bot().respond("What is my name?")


def test_greeting_uses_remembered_name():
    bot = _bot()
    bot.respond("My name is Usman")
    assert "Usman" in bot.respond("Hi")


def test_weather_smalltalk():
    reply = _bot().respond("How is the weather today?")
    assert "weather" in reply.lower()
    assert "live weather" in reply


def test_help_lists_capabilities():
    reply = _bot().respond("help")
    assert "my name is" in reply
    assert "weather" in reply


def test_goodbye_uses_name_when_known():
    bot = _bot()
    bot.respond("My name is Usman")
    assert bot.respond("Goodbye") == \
        "Goodbye, Usman! It was nice chatting with you."


def test_unknown_message_gets_fallback():
    reply = _bot().respond("Tell me a joke about cats")
    assert "not sure I follow" in reply


def test_turns_are_counted():
    bot = _bot()
    bot.respond("Hi")
    bot.respond("help")
    assert bot.context["turns"] == 2


def test_empty_message_rejected():
    with pytest.raises(ValueError):
        _bot().respond("   ")


def test_non_string_message_rejected():
    with pytest.raises(TypeError):
        _bot().respond(42)


def test_demo_script_runs_end_to_end():
    bot = _bot()
    replies = [bot.respond(message) for message in DEMO_SCRIPT]
    assert len(replies) == len(DEMO_SCRIPT) == 7
    assert bot.user_name == "Usman"
    assert all(reply for reply in replies)
