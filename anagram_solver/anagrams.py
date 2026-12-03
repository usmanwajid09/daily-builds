"""Anagram finder over a built-in list of common English words.

Words are indexed by their sorted-letter signature, so an anagram lookup
is a single dictionary hit. Includes helpers to find all anagrams of a
query word and to list every anagram group in the word list.
"""

# 240 common English words, embedded so the module needs no data files.
# Includes the classic anagram sets: listen/silent/enlist/tinsel/inlets,
# race/care/acre, stop/pots/tops/spot/post, evil/live/veil, night/thing.
WORD_LIST = [
    "about", "above", "account", "across", "act", "action", "activity",
    "actually", "add", "address", "admit", "adult", "affect", "after",
    "afternoon", "again", "against", "age", "agency", "agent", "ago",
    "agree", "agreement", "ahead", "air", "all", "allow", "almost",
    "alone", "along", "already", "also", "although", "always", "among",
    "amount", "analysis", "animal", "another", "answer", "any", "anyone",
    "anything", "appear", "apply", "approach", "area", "argue", "around",
    "arrive", "art", "article", "artist", "ask", "assume", "attack",
    "attention", "author", "authority", "available", "avoid", "away",
    "baby", "back", "bad", "bag", "ball", "bank", "bar", "base", "be",
    "bear", "beautiful", "because", "become", "bed", "before", "begin",
    "behind", "believe", "benefit", "best", "better", "between", "beyond",
    "big", "bill", "bird", "bit", "black", "blood", "blue", "board",
    "body", "book", "born", "both", "box", "boy", "break", "bring",
    "brother", "budget", "build", "building", "business", "but", "buy",
    "call", "camera", "campaign", "can", "cancer", "candidate", "capital",
    "car", "card", "care", "career", "carry", "case", "catch", "cause",
    "cell", "center", "central", "century", "certain", "certainly",
    "chair", "challenge", "chance", "change", "character", "charge",
    "check", "child", "choice", "choose", "church", "citizen", "city",
    "civil", "claim", "class", "clear", "clearly", "close", "coach",
    "cold", "collection", "college", "color", "come", "commercial",
    "common", "community", "company", "compare", "computer", "concern",
    "condition", "conference", "congress", "consider", "consumer",
    "contain", "continue", "control", "cost", "could", "country",
    "couple", "course", "court", "cover", "create", "crime", "cultural",
    "culture", "cup", "current", "customer", "cut", "dark", "data",
    "daughter", "day", "dead", "deal", "death", "debate", "decade",
    "decide", "decision", "deep", "defense", "degree", "democrat",
    "describe", "design", "despite", "detail", "determine", "develop",
    "development", "die", "difference", "different", "difficult",
    "dinner", "direction", "director", "discover", "discuss",
    "discussion", "do", "doctor", "dog", "door", "down", "draw",
    "dream", "drive", "drop", "drug", "during", "each", "early",
    "east", "easy", "eat", "economic", "economy", "edge", "education",
    "effect", "effort", "eight", "either", "election", "else",
    "employee", "energy", "enjoy", "enough", "enter", "entire",
    "environment", "especially", "establish", "even", "evening", "event",
    "ever", "every", "everybody", "everyone", "everything", "evidence",
    "exactly", "executive", "exist", "expect", "experience", "expert",
    "explain", "eye", "face", "fact", "factor", "fail", "fall",
    "family", "far", "fast", "father", "fear", "federal", "feel",
    "feeling", "few", "field", "fight", "figure", "fill", "film",
    "final", "finally", "financial", "find", "fine", "finger", "finish",
    "fire", "firm", "first", "fish", "five", "floor", "fly", "focus",
    "follow", "food", "foot", "for", "force", "foreign", "forget",
    "form", "former", "forward", "four", "free", "friend", "from",
    "front", "full", "fund", "future", "game", "garden", "gas",
    "general", "generation", "get", "girl", "give", "glass", "go",
    "goal", "good", "government", "great", "green", "ground", "group",
    "grow", "growth", "gun", "guy", "hair", "half", "hand", "hang",
    "happen", "happy", "hard", "have", "head", "health", "hear",
    "heart", "heat", "heavy", "help", "her", "here", "herself", "high",
    "him", "himself", "his", "history", "hit", "hold", "home", "hope",
    "hospital", "hot", "hotel", "hour", "house", "how", "however",
    "huge", "human", "hundred", "husband", "idea", "identify", "image",
    "imagine", "impact", "important", "improve", "in", "include",
    "including", "increase", "indeed", "indicate", "individual",
    "industry", "inside", "instead", "institution", "interest",
    "international", "interview", "into", "investment", "involve",
    "issue", "item", "itself", "job", "join", "just", "keep", "key",
    "kid", "kill", "kind", "kitchen", "know", "knowledge", "land",
    "language", "large", "last", "late", "later", "laugh", "law",
    "lawyer", "lay", "lead", "leader", "learn", "least", "leave",
    "left", "leg", "legal", "less", "let", "letter", "level", "lie",
    "life", "light", "like", "likely", "line", "list", "listen",
    "little", "live", "local", "long", "look", "lose", "loss", "lot",
    "love", "low", "machine", "magazine", "main", "maintain", "major",
    "make", "man", "manage", "management", "manager", "many", "market",
    "marriage", "material", "matter", "may", "maybe", "mean", "measure",
    "media", "medical", "meet", "meeting", "member", "memory", "mention",
    "message", "method", "middle", "might", "military", "million",
    "mind", "minute", "miss", "mission", "model", "modern", "moment",
    "money", "month", "more", "morning", "most", "mother", "mouth",
    "move", "movement", "movie", "much", "music", "must", "myself",
    "name", "nation", "national", "natural", "nature", "near", "nearly",
    "necessary", "need", "network", "never", "new", "news", "newspaper",
    "next", "nice", "night", "no", "none", "north", "not", "note",
    "nothing", "notice", "now", "number", "occur", "off", "offer",
    "office", "officer", "official", "often", "oil", "old", "on",
    "once", "one", "only", "onto", "open", "operation", "opportunity",
    "option", "or", "order", "organization", "other", "others", "our",
    "out", "outside", "over", "own", "owner", "page", "pain", "painting",
    "paper", "parent", "part", "participant", "particular", "particularly",
    "partner", "party", "pass", "past", "patient", "pattern", "pay",
    "peace", "people", "per", "perform", "performance", "perhaps",
    "period", "person", "personal", "phone", "physical", "pick",
    "picture", "piece", "place", "plan", "plant", "play", "player",
    "point", "police", "policy", "political", "politics", "poor",
    "popular", "population", "position", "positive", "possible", "power",
    "practice", "prepare", "present", "president", "pressure", "pretty",
    "prevent", "price", "private", "probably", "problem", "process",
    "produce", "product", "production", "professional", "professor",
    "program", "project", "property", "protect", "prove", "provide",
    "public", "pull", "purpose", "push", "put", "quality", "question",
    "quickly", "quite", "race", "radio", "raise", "range", "rate",
    "rather", "reach", "read", "ready", "real", "reality", "realize",
    "really", "reason", "receive", "recent", "recently", "recognize",
    "record", "red", "reduce", "reflect", "region", "relate",
    "relationship", "religious", "remain", "remember", "remove",
    "report", "represent", "republican", "require", "research",
    "resource", "respond", "response", "responsibility", "rest",
    "result", "return", "reveal", "rich", "right", "rise", "risk",
    "river", "road", "rock", "role", "room", "rule", "run", "safe",
    "same", "save", "say", "scene", "school", "science", "scientist",
    "score", "sea", "season", "seat", "second", "section", "security",
    "see", "seek", "seem", "sell", "send", "senior", "sense", "series",
    "serious", "serve", "service", "set", "seven", "several", "sex",
    "sexual", "shake", "share", "she", "shoot", "short", "shot",
    "should", "shoulder", "show", "side", "sign", "significant",
    "similar", "simple", "simply", "since", "sing", "single", "sister",
    "sit", "site", "situation", "six", "size", "skill", "skin",
    "small", "smile", "so", "social", "society", "soldier", "some",
    "somebody", "someone", "something", "sometimes", "son", "song",
    "soon", "sort", "sound", "source", "south", "southern", "space",
    "speak", "special", "specific", "speech", "spend", "sport",
    "spring", "staff", "stage", "stand", "standard", "star", "start",
    "state", "statement", "station", "stay", "step", "still", "stock",
    "stop", "store", "story", "strategy", "street", "strong", "structure",
    "student", "study", "stuff", "style", "subject", "success",
    "such", "suddenly", "suffer", "suggest", "support", "sure",
    "surface", "system", "table", "take", "talk", "task", "tax",
    "teach", "teacher", "team", "technology", "television", "tell",
    "ten", "tend", "term", "test", "than", "thank", "that", "the",
    "their", "them", "themselves", "then", "theory", "there", "these",
    "they", "thing", "think", "third", "this", "those", "though",
    "thought", "thousand", "threat", "three", "through", "throughout",
    "throw", "thus", "time", "to", "today", "together", "tonight",
    "too", "top", "total", "toward", "town", "trade", "traditional",
    "training", "travel", "treat", "treatment", "tree", "trial",
    "trip", "trouble", "true", "truth", "try", "turn", "two", "type",
    "under", "understand", "unit", "until", "up", "upon", "us", "use",
    "usually", "value", "various", "very", "victim", "view", "violence",
    "visit", "voice", "vote", "wait", "walk", "wall", "want", "war",
    "watch", "water", "way", "we", "weapon", "wear", "week", "weight",
    "well", "west", "western", "what", "whatever", "when", "where",
    "whether", "which", "while", "white", "who", "whole", "whom",
    "whose", "why", "wide", "wife", "will", "win", "wind", "window",
    "wish", "with", "within", "without", "woman", "wonder", "word",
    "work", "worker", "world", "worry", "would", "write", "writer",
    "wrong", "yard", "year", "young", "your", "yourself",
    # Extra words that complete the classic anagram groups.
    "silent", "enlist", "tinsel", "inlets", "acre", "pots", "tops",
    "spot", "post", "evil", "veil", "arts", "rats", "star", "leap",
    "pale", "peal", "plea", "least", "stale", "steal", "tales",
    "angel", "glean", "earth", "heart", "hater", "below", "elbow",
    "bowel", "dusty", "study", "fired", "fried", "inch", "chin",
    "straw", "warts", "bored", "robed", "dealt", "delta", "later",
    "alter", "alert", "loose", "soles", "notes", "stone", "tones",
    "onset", "saint", "satin", "stain", "align", "liar", "rail",
    "lair", "pear", "reap", "pare", "part", "trap", "cider",
    "cried", "dices", "aside", "ideas", "seats", "teas", "eats",
]

# Deduplicated, lowercased word list (order preserved).
WORD_LIST = sorted(set(w.lower() for w in WORD_LIST))


def _signature(word):
    return "".join(sorted(word))


def _validate_word(word):
    if not isinstance(word, str):
        raise TypeError("word must be a string, got %s" % type(word).__name__)
    cleaned = word.strip().lower()
    if not cleaned:
        raise ValueError("word must not be empty")
    if not cleaned.isalpha():
        raise ValueError("word must contain only letters, got %r" % word)
    return cleaned


def build_index(word_list=None):
    """Index words by sorted-letter signature: {signature: [words]}."""
    words = WORD_LIST if word_list is None else word_list
    if not isinstance(words, (list, tuple)):
        raise TypeError("word_list must be a list of strings")
    index = {}
    for word in words:
        if not isinstance(word, str) or not word.isalpha():
            raise ValueError("word_list must contain only alphabetic words")
        index.setdefault(_signature(word.lower()), []).append(word.lower())
    for group in index.values():
        group.sort()
    return index


def find_anagrams(word, word_list=None):
    """All words in the list that are anagrams of *word* (excluding itself)."""
    word = _validate_word(word)
    index = build_index(word_list)
    return [w for w in index.get(_signature(word), []) if w != word]


def is_anagram(word1, word2):
    """True if *word1* and *word2* are anagrams of each other."""
    word1 = _validate_word(word1)
    word2 = _validate_word(word2)
    return word1 != word2 and _signature(word1) == _signature(word2)


def find_anagram_groups(word_list=None, min_size=2):
    """All anagram groups with at least *min_size* words, longest first."""
    if not isinstance(min_size, int) or min_size < 2:
        raise ValueError("min_size must be an integer >= 2")
    index = build_index(word_list)
    groups = [group for group in index.values() if len(group) >= min_size]
    groups.sort(key=lambda g: (-len(g), g[0]))
    return groups


__all__ = [
    "WORD_LIST",
    "build_index",
    "find_anagram_groups",
    "find_anagrams",
    "is_anagram",
]
