"""ELIZA-style reflective chatbot (stdlib only).

Pattern/response rules (regex-based, keyword ranked), pronoun
reflection, and a small memory of earlier topics.
"""

import random
import re

__all__ = ["Chatbot", "REFLECTIONS", "run_scripted_conversation"]

# Pronoun / verb reflection, applied word by word.
REFLECTIONS = {
    "i": "you",
    "you": "I",
    "me": "you",
    "my": "your",
    "your": "my",
    "mine": "yours",
    "yours": "mine",
    "am": "are",
    "are": "am",
    "was": "were",
    "were": "was",
    "i'm": "you're",
    "you're": "i'm",
    "i've": "you've",
    "you've": "i've",
    "i'll": "you'll",
    "you'll": "i'll",
    "myself": "yourself",
    "yourself": "myself",
    "us": "you",
    "we": "you",
}

# Words worth remembering as "topics" when the user mentions them.
_TOPIC_STOPWORDS = {
    "i", "you", "he", "she", "it", "we", "they", "me", "my", "your",
    "the", "a", "an", "and", "or", "but", "is", "am", "are", "was",
    "were", "feel", "feeling", "felt", "need", "want", "like", "love",
    "hate", "think", "know", "very", "really", "just", "so", "too",
    "because", "why", "what", "when", "where", "how", "can", "could",
    "would", "should", "will", "do", "does", "did", "have", "has",
    "had", "not", "no", "yes", "hello", "hi", "hey", "please", "thanks",
    "thank", "sorry", "about", "with", "for", "from", "that", "this",
    "there", "here", "today", "yesterday", "tomorrow", "always",
    "never", "sometimes", "often", "maybe", "good", "bad", "sad",
    "happy", "angry", "tired", "anxious", "stressed", "mother",
    "father", "sister", "brother", "family", "friend", "friends",
    "work", "school", "job", "university", "exam", "exams", "teacher",
    "boss", "money", "sleep", "health", "life", "dog", "cat",
    "goodbye", "bye", "way", "more", "less",
}


def reflect(fragment, capitalize_first=True):
    """Reflect pronouns/verbs in *fragment* (e.g. 'my mother' -> 'your mother').

    Punctuation attached to a word is preserved. When *capitalize_first*
    is true (the default, for a standalone fragment), a capitalised first
    word stays capitalised ("I am" -> "You are"); pass False when the
    fragment will sit mid-sentence inside a response template.
    """
    if not isinstance(fragment, str):
        raise TypeError("reflect() expects a string, got %s" % type(fragment).__name__)
    words = fragment.split()
    reflected = []
    for idx, word in enumerate(words):
        match = re.match(r"^(\W*)([\w']+)(\W*)$", word)
        if not match:
            reflected.append(word)
            continue
        lead, core, trail = match.groups()
        lower = core.lower()
        new = REFLECTIONS.get(lower, core)
        # Only preserve capitalisation on the first word of the fragment,
        # and only when it stands alone: "I" is always capitalised in
        # English, but mid-sentence it must reflect to lowercase "you"
        # ("Why do I feel sad?" -> "you feel sad", not "You feel sad").
        if capitalize_first and idx == 0 and core[:1].isupper() and new[:1].islower():
            new = new[:1].upper() + new[1:]
        elif capitalize_first and idx == 0 and core.isupper():
            new = new.upper()
        reflected.append(lead + new + trail)
    result = " ".join(reflected)
    return result


class Chatbot:
    """A small ELIZA-style chatbot.

    Rules are (regex, [response templates]) pairs, ordered most specific
    first; the first matching rule wins. ``{0}`` in a template is filled
    with the reflected first capture group. The bot also remembers
    interesting nouns the user mentions and can refer back to them.
    """

    # (pattern, [responses]) — most specific first.
    RULES = [
        # Greetings.
        (r"\b(hello|hi|hey|good morning|good afternoon|good evening)\b.*",
         ["Hello! How are you feeling today?",
          "Hi there. What is on your mind today?"]),
        # "Why ..." questions come before the feeling rules: "Why do I feel
        # sad?" is a why-question, not a feeling statement. (Leading
        # do/does/did/is/are stripped so the reflected fragment reads
        # naturally: "why do I feel sad" -> "Why do you think you feel sad?").
        (r".*\bwhy (?:do|does|did|is|are|was|were)?\s*(.+)",
         ["Why do you think {0}?",
          "That is an interesting question. What is your own guess about why {0}?"]),
        # Feelings — specific emotion first.
        (r".*\bi feel (sad|unhappy|down|depressed|lonely)\b.*",
         ["I'm sorry you feel {0}. What do you think is making you feel {0}?",
          "Feeling {0} is hard. Would you like to talk about what happened?"]),
        (r".*\bi feel (happy|great|good|excited|wonderful)\b.*",
         ["That's wonderful that you feel {0}! What made you feel {0}?",
          "I'm glad you feel {0}. Tell me more about it."]),
        (r".*\bi feel (angry|annoyed|frustrated|mad)\b.*",
         ["What made you feel {0}? Sometimes talking about it helps.",
          "Feeling {0} is understandable. What happened?"]),
        (r".*\bi feel (tired|exhausted|anxious|stressed|worried|scared|afraid)\b.*",
         ["I'm sorry you feel {0}. What is weighing on you most right now?",
          "Feeling {0} can be draining. Can you tell me more about it?"]),
        (r".*\bi feel (.+)",
         ["Why do you feel {0}?",
          "How long have you felt {0}?",
          "Tell me more about feeling {0}."]),
        # Family — more specific than the generic "my ..." rule.
        (r".*\bmy (mother|mom|mum|father|dad|sister|brother|family|parents)\b(.*)",
         ["Tell me more about your {0}.",
          "How does your {0} make you feel?",
          "What is your relationship with your {0} like?"]),
        # Work / school.
        (r".*\b(work|job|school|university|college|exam|exams|study|studying|teacher|boss|class)\b(.*)",
         ["How is {0} going for you lately?",
          "What about {0} is on your mind?",
          "Tell me more about {0}."]),
        # "I need ..."
        (r".*\bi need (.+)",
         ["Why do you need {0}?",
          "Would getting {0} really help you?",
          "What would change if you had {0}?"]),
        # "I am ..."
        (r".*\bi am (.+)",
         ["How long have you been {0}?",
          "Why do you think you are {0}?",
          "Do you enjoy being {0}?"]),
        # "I can't / I cannot ..."
        (r".*\bi (?:can't|cannot|can not) (.+)",
         ["What stops you from being able to {0}?",
          "Have you tried to {0} before? What happened?"]),
        # "I think ..."
        (r".*\bi think (.+)",
         ["Why do you think {0}?",
          "Do you doubt that {0}?",
          "What makes you think {0}?"]),
        # "I want ..."
        (r".*\bi want (.+)",
         ["Why do you want {0}?",
          "What would having {0} mean to you?",
          "What stops you from getting {0}?"]),
        # Yes / no answers.
        (r"^\s*(yes|yeah|yep|sure)\s*[.!?]?\s*$",
         ["You seem quite sure. Can you tell me more?",
          "I see. Why do you say yes?"]),
        (r"^\s*(no|nope|not really)\s*[.!?]?\s*$",
         ["Why not? Can you tell me more?",
          "Are you sure? What makes you say no?"]),
        # Goodbye.
        (r".*\b(bye|goodbye|see you|good night)\b.*",
         ["Goodbye. It was nice talking to you. Take care!",
          "Goodbye! I hope you feel a little better. Come back any time."]),
        # Fallback.
        (r".*",
         ["Please go on.",
          "Tell me more about that.",
          "That is interesting. Can you say more?",
          "How does that make you feel?",
          "I see. And how does that relate to what you said earlier?"]),
    ]

    FALLBACK_RESPONSES = [
        "Please go on.",
        "Tell me more about that.",
        "That is interesting. Can you say more?",
        "How does that make you feel?",
        "I see. And how does that relate to what you said earlier?",
    ]

    def __init__(self, seed=None):
        self.random = random.Random(seed)
        self.memory = []          # remembered topics, in order mentioned
        self._seen_topics = set()
        self.turns = 0
        self._last_recall_turn = 0  # cooldown so recalls don't repeat

    # -- memory ------------------------------------------------------
    def _remember(self, text):
        """Collect interesting nouns from *text* as topics to recall later."""
        for word in re.findall(r"[a-zA-Z][a-zA-Z\-']*", text.lower()):
            word = word.strip("-'")
            if len(word) < 3 or word in _TOPIC_STOPWORDS:
                continue
            if word not in self._seen_topics:
                self._seen_topics.add(word)
                self.memory.append(word)

    def recall(self):
        """Return a sentence referring back to an earlier topic, or None."""
        if not self.memory:
            return None
        topic = self.memory[-1]
        return "Earlier you mentioned %s. How is that going?" % topic

    # -- conversation -------------------------------------------------
    def respond(self, text):
        """Return the bot's reply to *text*.

        Raises ValueError for empty/blank input and TypeError for
        non-string input.
        """
        if not isinstance(text, str):
            raise TypeError(
                "respond() expects a string, got %s" % type(text).__name__
            )
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("respond() needs some text — empty input has nothing to reply to")

        self.turns += 1
        self._remember(cleaned)

        # Occasionally refer back to an earlier topic instead of a fresh
        # rule reply (only after a few turns, only sometimes, and with a
        # cooldown so recalls don't repeat back-to-back). Skip when the
        # user is greeting or saying goodbye.
        lowered = cleaned.lower()
        if (
            self.turns >= 4
            and len(self.memory) >= 2
            and self.turns - self._last_recall_turn >= 3
            and self.random.random() < 0.35
            and not re.search(r"\b(hello|hi|hey|bye|goodbye)\b", lowered)
        ):
            recalled = self.recall()
            if recalled:
                self._last_recall_turn = self.turns
                return recalled

        for pattern, responses in self.RULES:
            match = re.match(pattern, cleaned, re.IGNORECASE)
            if match:
                template = self.random.choice(responses)
                groups = match.groups()
                if "{0}" in template and groups and groups[0]:
                    fragment = groups[0].strip().rstrip("?.!")
                    # The fragment lands mid-sentence in the template.
                    template = template.format(reflect(fragment, capitalize_first=False))
                return template
        return self.random.choice(self.FALLBACK_RESPONSES)


def run_scripted_conversation(lines, seed=42):
    """Run a scripted conversation.

    *lines* is a list of user utterances. Returns a list of
    (user_line, bot_reply) tuples.
    """
    if not isinstance(lines, (list, tuple)):
        raise TypeError("run_scripted_conversation() expects a list of strings")
    bot = Chatbot(seed=seed)
    conversation = []
    for line in lines:
        conversation.append((line, bot.respond(line)))
    return conversation


if __name__ == "__main__":
    demo_lines = [
        "Hello",
        "I feel sad today",
        "My mother is worried about my exams",
        "I need more sleep",
        "I am tired of studying",
        "Why do I feel this way?",
        "Yes, I think so",
        "Goodbye",
    ]
    for user_line, reply in run_scripted_conversation(demo_lines):
        print("You: %s" % user_line)
        print("ELIZA: %s" % reply)
        print()
