"""Tests for the ELIZA-style chatbot."""

import pytest

from eliza_chatbot.eliza import (
    Chatbot,
    REFLECTIONS,
    reflect,
    run_scripted_conversation,
)


def make_bot(seed=0):
    return Chatbot(seed=seed)


# --- reflection -------------------------------------------------------

def test_reflect_pronouns():
    assert reflect("my mother") == "your mother"
    # Sentence-initial "I" reflects to a capitalised "You".
    assert reflect("I am tired") == "You are tired"
    assert reflect("I love my dog") == "You love your dog"


def test_reflect_me_and_mine():
    assert reflect("tell me about yourself") == "tell you about myself"
    assert reflect("that is mine") == "that is yours"


def test_reflect_non_string_raises():
    with pytest.raises(TypeError):
        reflect(123)


def test_reflection_in_response():
    bot = make_bot()
    reply = bot.respond("I am happy")
    assert "you" in reply.lower() or "your" in reply.lower()
    # The captured "happy" is reflected back into the reply.
    assert "happy" in reply.lower()


# --- keyword ranking / specific rules ----------------------------------

def test_feeling_sad_beats_generic_feel():
    bot = make_bot()
    reply = bot.respond("I feel sad")
    assert "sad" in reply.lower()
    assert "sorry" in reply.lower() or "hard" in reply.lower()


def test_specific_feeling_beats_generic():
    # "I feel happy" must hit the happy rule, not the generic feel rule.
    bot = make_bot()
    reply = bot.respond("I feel happy")
    assert "happy" in reply.lower()
    assert "wonderful" in reply.lower() or "glad" in reply.lower()


def test_family_rule():
    bot = make_bot()
    reply = bot.respond("My mother worries about me")
    assert "mother" in reply.lower()


def test_work_school_rule():
    bot = make_bot()
    reply = bot.respond("My exams are next week")
    assert "exam" in reply.lower()


def test_i_need_rule():
    bot = make_bot()
    reply = bot.respond("I need more sleep")
    assert "sleep" in reply.lower()


def test_i_am_rule():
    bot = make_bot()
    reply = bot.respond("I am bored")
    assert "bored" in reply.lower()


def test_why_rule_reflects():
    bot = make_bot()
    reply = bot.respond("Why do I feel sad?")
    assert "you feel sad" in reply.lower()


def test_yes_no_rules():
    bot = make_bot()
    assert "yes" in bot.respond("yes").lower() or "sure" in bot.respond("yes").lower()
    bot2 = make_bot()
    reply = bot2.respond("no")
    assert "no" in reply.lower() or "why not" in reply.lower()


def test_greeting_rule():
    bot = make_bot()
    reply = bot.respond("Hello")
    assert any(w in reply.lower() for w in ("hello", "hi", "how are you"))


def test_goodbye_rule():
    bot = make_bot()
    reply = bot.respond("Goodbye")
    assert "goodbye" in reply.lower()


# --- memory --------------------------------------------------------------

def test_memory_stores_topics():
    bot = make_bot()
    bot.respond("My mother likes gardening")
    assert "gardening" in bot.memory
    assert "mother" in bot.memory or "gardening" in bot.memory


def test_memory_recall_mentions_earlier_topic():
    bot = make_bot()
    bot.respond("I love photography")
    recalled = bot.recall()
    assert recalled is not None
    assert "photography" in recalled.lower()
    assert "earlier you mentioned" in recalled.lower()


def test_recall_empty_memory_returns_none():
    assert make_bot().recall() is None


def test_memory_recall_during_conversation():
    # Drive enough turns that the bot refers back to an earlier topic.
    bot = Chatbot(seed=7)
    lines = [
        "Hello",
        "I feel stressed about my exams",
        "My mother keeps asking about university",
        "I need a break from studying",
        "I am tired",
        "Work is piling up",
        "I want to relax",
        "I think I need sleep",
    ]
    replies = [bot.respond(line) for line in lines]
    assert any("earlier you mentioned" in r.lower() for r in replies)


# --- fallback ------------------------------------------------------------

def test_fallback_for_unmatched_input():
    bot = make_bot()
    reply = bot.respond("Blorp zizzle wumpus")
    assert reply in Chatbot.FALLBACK_RESPONSES


# --- validation / edge cases ---------------------------------------------

def test_empty_input_raises_value_error():
    bot = make_bot()
    with pytest.raises(ValueError):
        bot.respond("")
    with pytest.raises(ValueError):
        bot.respond("   ")


def test_non_string_input_raises_type_error():
    bot = make_bot()
    with pytest.raises(TypeError):
        bot.respond(None)
    with pytest.raises(TypeError):
        bot.respond(42)
    with pytest.raises(TypeError):
        bot.respond(["hello"])


def test_reflections_table_covers_core_pairs():
    for pair in (("i", "you"), ("my", "your"), ("me", "you"), ("am", "are")):
        assert REFLECTIONS[pair[0]] == pair[1]


# --- scripted conversation ------------------------------------------------

def test_run_scripted_conversation():
    convo = run_scripted_conversation(["Hello", "I feel sad", "Goodbye"], seed=1)
    assert len(convo) == 3
    assert convo[0][0] == "Hello"
    assert all(isinstance(user, str) and isinstance(reply, str)
               for user, reply in convo)
    assert all(reply.strip() for _, reply in convo)


def test_run_scripted_conversation_bad_input():
    with pytest.raises(TypeError):
        run_scripted_conversation("not a list")


def test_different_seeds_can_vary_replies():
    replies = {Chatbot(seed=s).respond("Tell me about life") for s in range(5)}
    assert len(replies) > 1  # fallback pool has several responses
