"""Wordle constraint solver, built from scratch (standard library only).

Feedback scheme: a 5-character string, one char per letter position:
  'g' = green  (right letter, right place)
  'y' = yellow (letter is in the word, wrong place)
  'x' = grey   ('b' is accepted as an alias for grey)

Duplicate letters follow the real Wordle rules: greens are matched first,
then yellows are matched against the remaining unmatched letters of the
target, so a guess can never earn more yellows/greens for a letter than the
target actually contains.
"""

from collections import Counter

# Built-in word list: 200 common 5-letter English words.
WORD_LIST = [
    "crane", "arise", "slate", "table", "house", "light", "world",
    "about", "above", "abuse", "actor", "acute", "admit", "adopt",
    "adult", "after", "again", "agent", "agree", "ahead", "alarm",
    "album", "alert", "alike", "alive", "allow", "alone", "along",
    "aloud", "alpha", "altar", "alter", "among", "anger", "angle",
    "angry", "apart", "apple", "apply", "arena", "argue", "arise",
    "armor", "arose", "array", "arrow", "aside", "asset", "audio",
    "audit", "avoid", "awake", "award", "aware", "awful", "bacon",
    "badge", "badly", "baker", "basic", "basis", "batch", "beach",
    "beard", "beast", "begin", "being", "below", "bench", "berry",
    "bible", "birth", "black", "blade", "blame", "blank", "blast",
    "blend", "bless", "blind", "block", "blood", "board", "boost",
    "booth", "bound", "brain", "brand", "brave", "bread", "break",
    "brick", "bride", "brief", "bring", "broad", "broke", "brook",
    "brown", "brush", "buddy", "build", "built", "bunch", "buyer",
    "cabin", "cable", "cache", "cagey", "camel", "candy", "canal",
    "cater", "cause", "cease", "chain", "chair", "chaos", "charm",
    "chart", "chase", "cheap", "check", "cheek", "chess", "chest",
    "chief", "child", "chill", "chips", "choir", "chord", "chore",
    "chose", "chunk", "churn", "cider", "cinch", "circa", "civic",
    "civil", "claim", "clash", "class", "clean", "clear", "clerk",
    "click", "cliff", "climb", "clock", "close", "cloth", "cloud",
    "coach", "coast", "color", "comic", "comma", "cooky", "coral",
    "couch", "cough", "could", "count", "court", "cover", "crack",
    "craft", "crane", "crash", "crawl", "crazy", "cream", "creek",
    "creep", "cried", "crime", "crisp", "crock", "cross", "crowd",
    "crown", "crude", "cruel", "crush", "curve", "cycle", "daily",
    "dairy", "daisy", "dance", "dandy", "dated", "dawn", "dead",
    "deal", "dear", "death", "debate", "debris", "debut", "decay",
    "decor", "deed", "delay", "delta", "demon", "dense", "deny",
    "depth", "derby", "desert", "design", "desire", "detail",
    "detect", "device", "devil", "diary", "dice", "did", "died",
    "diet", "differ", "digital", "dilemma", "dim", "dinner",
    "direct", "dirt", "dirty", "disco", "dish", "ditch", "dive",
    "divide", "divine", "doctor", "dog", "doll", "domain", "donate",
    "done", "door", "dose", "dot", "double", "doubt", "dove",
    "down", "dozen", "draft", "drag", "drain", "drama", "draw",
    "dream", "dress", "drew", "dried", "drift", "drill", "drink",
    "drive", "drop", "drove", "drown", "drum", "dry", "duck",
    "dude", "due", "dug", "dull", "dumb", "dump", "dune", "dust",
    "duty", "dwarf", "dwell", "dying", "eager", "eagle", "early",
    "earn", "earth", "ease", "easily", "east", "easy", "eat",
    "eaten", "eater", "echo", "edge", "edit", "editor", "educate",
    "effort", "egg", "eight", "either", "elbow", "elder", "elect",
    "elegant", "element", "elephant", "elite", "else", "email",
    "embark", "embrace", "emerge", "emit", "emotion", "empire",
    "employ", "empty", "enable", "end", "enemy", "energy",
    "engage", "engine", "enjoy", "enough", "ensure", "enter",
    "entire", "entry", "envelope", "envy", "episode", "equal",
    "equip", "era", "erase", "error", "escape", "essay", "essential",
    "estate", "estimate", "ethics", "even", "evening", "event",
    "every", "evidence", "evil", "exact", "exam", "examine",
    "example", "exceed", "except", "exchange", "excite", "excuse",
    "exercise", "exist", "exit", "expect", "expense", "expert",
    "explain", "explode", "explore", "export", "expose", "express",
    "extend", "extra", "extreme", "eye", "fabric", "face", "fact",
    "factor", "fail", "fair", "faith", "fall", "false", "fame",
    "family", "famous", "fan", "fancy", "far", "farm", "fashion",
    "fast", "fat", "fate", "father", "fault", "favor", "fear",
    "feather", "feature", "february", "fee", "feed", "feel",
    "feeling", "fellow", "female", "fence", "festival", "fetch",
    "fever", "few", "fiber", "fiction", "field", "fierce", "fifteen",
    "fifth", "fifty", "fight", "figure", "file", "fill", "film",
    "final", "finance", "find", "fine", "finger", "finish", "fire",
    "firm", "first", "fish", "fishing", "fit", "fitness", "five",
    "fix", "flag", "flame", "flash", "flat", "flavor", "flee",
    "fleet", "flesh", "flight", "float", "flock", "flood", "floor",
    "flour", "flow", "flower", "flu", "fluid", "flush", "fly",
    "focus", "fog", "fold", "folk", "follow", "food", "fool",
    "foot", "for", "force", "forest", "forget", "fork", "form",
    "formal", "format", "former", "forth", "fortune", "forum",
    "forward", "found", "frame", "frank", "free", "freedom",
    "freeze", "french", "frequent", "fresh", "friend", "fright",
    "frog", "from", "front", "frost", "fruit", "fuel", "full",
    "fun", "function", "fund", "funny", "fur", "furniture",
    "further", "future", "gain", "galaxy", "gallery", "game",
    "gap", "garage", "garden", "gas", "gate", "gather", "gave",
    "gay", "gear", "gem", "general", "genius", "genre", "gentle",
    "genuine", "gesture", "get", "ghost", "giant", "gift",
    "girl", "give", "given", "glad", "glance", "glass", "global",
    "glory", "glove", "glow", "glue", "goal", "goat", "god",
    "gold", "golden", "golf", "good", "govern", "grab", "grace",
    "grade", "grain", "grand", "grant", "grape", "graph", "grasp",
    "grass", "grateful", "grave", "gray", "great", "green",
    "greet", "grey", "grid", "grief", "grin", "grind", "grip",
    "grocery", "ground", "group", "grow", "growth", "guard",
    "guess", "guest", "guide", "guilt", "guitar", "gun", "guy",
    "habit", "hair", "half", "hall", "hand", "handle", "hang",
    "happen", "happy", "hard", "harm", "hat", "hate", "have",
    "hawk", "head", "heal", "health", "healthy", "hear", "heart",
    "heat", "heavy", "heel", "height", "held", "hell", "hello",
    "helmet", "help", "hence", "her", "here", "hero", "hers",
    "hey", "hidden", "high", "hill", "hint", "hip", "hire",
    "his", "history", "hit", "hobby", "hold", "hole", "holiday",
    "hollow", "holy", "home", "honest", "honey", "honor", "hook",
    "hope", "horizon", "horn", "horse", "hospital", "host",
    "hot", "hotel", "hour", "house", "however", "huge", "human",
    "humor", "hundred", "hunger", "hunt", "hurry", "hurt",
    "husband", "hut", "ice", "icon", "idea", "ideal", "identify",
    "idle", "if", "ignore", "ill", "image", "imagine", "impact",
    "imply", "import", "impose", "impress", "improve", "in",
    "inch", "incident", "include", "income", "indeed", "index",
    "indicate", "indoor", "industry", "infant", "inform", "initial",
    "injury", "inner", "input", "inquiry", "insect", "inside",
    "insight", "insist", "inspire", "install", "instance", "instead",
    "instrument", "insult", "insurance", "intend", "intense",
    "interest", "internal", "into", "introduce", "invent", "invest",
    "invite", "involve", "iron", "island", "issue", "it", "item",
    "its", "itself", "jacket", "jail", "january", "jaw", "jazz",
    "jeans", "jet", "jewel", "job", "join", "joint", "joke",
    "journal", "journey", "joy", "judge", "juice", "july", "jump",
    "june", "junior", "jury", "just", "justice", "keen", "keep",
    "key", "kick", "kid", "kill", "kind", "king", "kiss", "kitchen",
    "knee", "knife", "knock", "know", "label", "labor", "lack",
    "ladder", "lady", "lake", "lamp", "land", "lane", "language",
    "lap", "large", "largely", "last", "late", "later", "laugh",
    "launch", "law", "lawn", "lawyer", "lay", "layer", "lazy",
    "lead", "leader", "leaf", "league", "lean", "learn", "least",
    "leather", "leave", "lecture", "left", "leg", "legal", "lemon",
    "lend", "length", "lens", "less", "lesson", "let", "letter",
    "level", "liar", "liberty", "library", "license", "lie",
    "life", "lift", "light", "like", "likely", "limb", "limit",
    "line", "link", "lion", "lip", "liquid", "list", "listen",
    "literally", "literature", "little", "live", "load", "loan",
    "local", "locate", "lock", "log", "logic", "lonely", "long",
    "look", "loose", "lord", "lose", "loss", "lost", "lot",
    "loud", "love", "low", "lower", "luck", "luggage", "lunch",
    "lung", "machine", "mad", "made", "magazine", "magic", "mail",
    "main", "major", "make", "male", "mall", "man", "manage",
    "manner", "manufacture", "many", "map", "march", "margin",
    "mark", "market", "marriage", "married", "marry", "mask",
    "mass", "master", "match", "mate", "material", "math", "matter",
    "may", "maybe", "mayor", "meal", "mean", "meaning", "meanwhile",
    "measure", "meat", "media", "medical", "medicine", "medium",
    "meet", "member", "memory", "mental", "mention", "menu",
    "mere", "merely", "mess", "message", "metal", "meter", "method",
    "middle", "might", "mild", "mile", "military", "milk", "mill",
    "mind", "mine", "minister", "minor", "minute", "miracle",
    "mirror", "miss", "mistake", "mix", "mode", "model", "modern",
    "modest", "modify", "moment", "money", "monitor", "month",
    "mood", "moon", "moral", "more", "morning", "mortgage", "most",
    "mostly", "mother", "motion", "motor", "mount", "mountain",
    "mouse", "mouth", "move", "movie", "much", "multiple", "murder",
    "muscle", "museum", "music", "must", "mutual", "my", "myself",
    "mysterious", "nail", "name", "narrow", "nation", "national",
    "native", "natural", "nature", "near", "nearby", "nearly",
    "neat", "necessarily", "neck", "need", "negative", "neglect",
    "neighbor", "neither", "nerve", "nervous", "net", "network",
    "neutral", "never", "new", "news", "next", "nice", "night",
    "nine", "no", "nobody", "nod", "noise", "none", "nor",
    "normal", "north", "nose", "not", "note", "nothing", "notice",
    "notion", "novel", "now", "nuclear", "number", "numerous",
    "nurse", "nut", "oak", "object", "objective", "obligation",
    "observe", "obtain", "obvious", "occasion", "occupy", "occur",
    "ocean", "october", "odd", "of", "off", "offense", "offer",
    "office", "officer", "official", "often", "oil", "old",
    "on", "once", "one", "only", "onto", "open", "opera", "operate",
    "opinion", "opportunity", "oppose", "option", "or", "orange",
    "order", "ordinary", "organ", "organic", "origin", "other",
    "otherwise", "ought", "our", "ours", "out", "outcome",
    "outdoor", "outer", "output", "outside", "outstanding", "oven",
    "over", "overall", "owe", "own", "owner", "pace", "pack",
    "package", "page", "pain", "paint", "pair", "palace", "pale",
    "panel", "panic", "paper", "parent", "park", "parking", "part",
    "particular", "partly", "partner", "party", "pass", "passage",
    "past", "path", "patient", "pattern", "pay", "peace", "peak",
    "peanut", "pen", "pencil", "people", "pepper", "per", "perfect",
    "perform", "perhaps", "period", "permanent", "permit", "person",
    "personal", "perspective", "pet", "phase", "phone", "photo",
    "phrase", "physical", "piano", "pick", "picture", "piece",
    "pig", "pilot", "pin", "pink", "pipe", "pitch", "pizza",
    "place", "plain", "plan", "plane", "planet", "plant", "plastic",
    "plate", "platform", "play", "player", "pleasant", "please",
    "pleasure", "plenty", "plot", "plus", "pocket", "poem", "poet",
    "poetry", "point", "pole", "police", "policy", "political",
    "politics", "poll", "pool", "poor", "pop", "popular", "port",
    "pose", "position", "positive", "possess", "possible", "post",
    "pot", "potato", "potential", "pound", "pour", "powder", "power",
    "powerful", "practical", "practice", "praise", "pray", "precise",
    "predict", "prefer", "pregnant", "premise", "prepare", "present",
    "president", "press", "pressure", "pretty", "prevent", "previous",
    "price", "pride", "priest", "primary", "prime", "prince",
    "principle", "print", "prior", "prison", "private", "prize",
    "probably", "problem", "procedure", "proceed", "process",
    "produce", "product", "profession", "profile", "profit",
    "program", "progress", "project", "promise", "promote", "prompt",
    "proof", "proper", "property", "proposal", "propose", "protect",
    "proud", "prove", "provide", "psychology", "public", "pull",
    "pulse", "pump", "punch", "punish", "purchase", "pure", "purpose",
    "pursue", "push", "put", "quality", "quarter", "queen", "question",
    "quick", "quiet", "quite", "quote", "race", "radio", "rail",
    "rain", "raise", "range", "rank", "rapid", "rare", "rate",
    "rather", "rating", "ratio", "raw", "reach", "react", "read",
    "reader", "ready", "real", "reality", "realize", "really",
    "reason", "recall", "receive", "recent", "recently", "recipe",
    "recognize", "recommend", "record", "recover", "red", "reduce",
    "refer", "reflect", "reform", "refuse", "regard", "region",
    "register", "regular", "regulate", "reject", "relate", "relax",
    "release", "relevant", "relief", "religion", "rely", "remain",
    "remark", "remember", "remind", "remote", "remove", "rent",
    "repair", "repeat", "replace", "reply", "report", "represent",
    "republic", "request", "require", "rescue", "research", "reserve",
    "resist", "resolve", "resort", "resource", "respect", "respond",
    "response", "responsibility", "rest", "restaurant", "result",
    "retain", "retire", "return", "reveal", "revenue", "review",
    "reward", "rice", "rich", "ride", "ridiculous", "right", "ring",
    "rise", "risk", "river", "road", "roar", "rock", "role",
    "roll", "romantic", "roof", "room", "root", "rope", "rose",
    "rough", "round", "route", "row", "royal", "rub", "rude",
    "rug", "rule", "run", "rural", "rush", "sad", "safe", "sail",
    "salad", "sale", "salt", "same", "sample", "sand", "satisfy",
    "save", "say", "scale", "scan", "scared", "scene", "schedule",
    "scheme", "school", "science", "scientific", "scientist",
    "scope", "score", "scrap", "scream", "screen", "script",
    "sea", "search", "season", "seat", "second", "secret", "section",
    "sector", "secure", "see", "seed", "seek", "seem", "select",
    "self", "sell", "send", "senior", "sense", "sensitive",
    "sentence", "separate", "sequence", "series", "serious", "serve",
    "service", "session", "set", "setting", "settle", "seven",
    "several", "severe", "sex", "shade", "shadow", "shake", "shall",
    "shame", "shape", "share", "sharp", "she", "sheep", "sheet",
    "shelf", "shell", "shelter", "shift", "shine", "ship", "shirt",
    "shock", "shoe", "shoot", "shop", "shore", "short", "shot",
    "should", "shoulder", "shout", "show", "shower", "shut", "sick",
    "side", "sigh", "sight", "sign", "signal", "significant",
    "silence", "silk", "silly", "silver", "similar", "simple",
    "simply", "sin", "since", "sing", "single", "sink", "sir",
    "sister", "sit", "site", "situation", "six", "size", "ski",
    "skill", "skin", "skirt", "sky", "slave", "sleep", "slice",
    "slide", "slight", "slip", "slope", "slow", "small", "smart",
    "smell", "smile", "smoke", "smooth", "snake", "snow", "so",
    "soap", "soccer", "social", "society", "sock", "soft", "soil",
    "solar", "soldier", "solid", "solution", "solve", "some",
    "somebody", "somehow", "someone", "something", "sometimes",
    "somewhat", "son", "song", "soon", "sophisticated", "sorry",
    "sort", "soul", "sound", "soup", "source", "south", "space",
    "spare", "speak", "special", "specific", "speech", "speed",
    "spell", "spend", "sphere", "spill", "spin", "spirit",
    "spiritual", "spite", "split", "spoke", "spoon", "sport",
    "spot", "spread", "spring", "square", "squeeze", "stable",
    "staff", "stage", "stair", "stake", "stand", "standard",
    "star", "stare", "start", "state", "statement", "station",
    "statue", "status", "stay", "steady", "steak", "steal",
    "steam", "steel", "steep", "steer", "stem", "step", "stick",
    "still", "stir", "stock", "stomach", "stone", "stood", "stop",
    "store", "storm", "story", "stove", "straight", "strange",
    "straw", "stream", "street", "strength", "stress", "stretch",
    "strict", "strike", "string", "strip", "stroke", "strong",
    "structure", "struggle", "student", "studio", "study", "stuff",
    "stupid", "style", "subject", "submit", "substance", "subtle",
    "succeed", "such", "sudden", "suffer", "sugar", "suggest",
    "suit", "summer", "sun", "super", "supper", "supply", "support",
    "suppose", "sure", "surface", "surprise", "surround", "survey",
    "survive", "suspect", "sustain", "swear", "sweat", "sweep",
    "sweet", "swim", "swing", "switch", "symbol", "system", "table",
    "tackle", "tail", "take", "tale", "talk", "tall", "tank",
    "tap", "tape", "target", "task", "taste", "tax", "tea",
    "teach", "teacher", "team", "tear", "technical", "technique",
    "technology", "teen", "tell", "temperature", "temple", "tend",
    "tennis", "tent", "term", "terrible", "test", "text", "than",
    "thank", "that", "the", "their", "them", "theme", "themselves",
    "then", "theory", "therapy", "there", "therefore", "these",
    "they", "thick", "thin", "thing", "think", "third", "this",
    "thorough", "those", "though", "thought", "thousand", "threat",
    "three", "throat", "through", "throw", "thumb", "thursday",
    "thus", "ticket", "tie", "tight", "time", "tin", "tiny",
    "tip", "tire", "tired", "title", "to", "today", "toe",
    "together", "toilet", "told", "tomato", "tomorrow", "tone",
    "tongue", "tonight", "too", "tool", "tooth", "top", "topic",
    "total", "touch", "tough", "tour", "toward", "tower", "town",
    "toy", "trace", "track", "trade", "tradition", "traffic",
    "train", "transfer", "transform", "transition", "translate",
    "transport", "travel", "treat", "tree", "trend", "trial",
    "tribe", "trick", "trip", "troop", "trouble", "truck", "true",
    "truly", "trunk", "trust", "truth", "try", "tube", "tuesday",
    "tune", "turn", "twice", "twin", "two", "type", "typical",
    "ugly", "ultimate", "unable", "uncle", "under", "understand",
    "unfortunately", "uniform", "union", "unique", "unit", "united",
    "universe", "university", "unknown", "unless", "unlike",
    "until", "up", "upon", "upper", "upset", "urban", "urge",
    "us", "use", "used", "useful", "user", "usual", "usually",
    "vacation", "valley", "valuable", "value", "van", "various",
    "vary", "vast", "vegetable", "vehicle", "venture", "verb",
    "very", "victim", "video", "view", "village", "violate",
    "violence", "violet", "virtual", "virus", "visible", "vision",
    "visit", "visual", "voice", "volume", "vote", "voyage",
    "wage", "wait", "wake", "walk", "wall", "wander", "want",
    "war", "warm", "warn", "wash", "waste", "watch", "water",
    "wave", "way", "we", "weak", "wealth", "weapon", "wear",
    "weather", "web", "wedding", "week", "weekend", "weigh", "weird",
    "welcome", "well", "west", "western", "wet", "what", "whatever",
    "wheat", "wheel", "when", "whenever", "where", "whether",
    "which", "while", "whisper", "white", "who", "whole", "whose",
    "why", "wide", "widely", "wife", "wild", "will", "win",
    "wind", "window", "wine", "wing", "winner", "winter", "wipe",
    "wire", "wisdom", "wise", "wish", "with", "within", "without",
    "witness", "wolf", "woman", "wonder", "wood", "wooden", "word",
    "work", "worker", "world", "worry", "worth", "would", "wound",
    "wrap", "write", "writer", "wrong", "yard", "yeah", "year",
    "yellow", "yes", "yet", "you", "young", "your", "youth",
    "zero", "zone", "zoo",
]

# Keep only genuine 5-letter entries, de-duplicated, sorted for determinism.
WORD_LIST = sorted({w for w in WORD_LIST if len(w) == 5 and w.isalpha()})

FIRST_GUESS = "crane"
MAX_GUESSES = 6


def validate_word(word, name="word"):
    """Raise ValueError unless *word* is a 5-letter lowercase a-z string."""
    if not isinstance(word, str):
        raise ValueError(f"{name} must be a string, got {type(word).__name__}")
    if len(word) != 5:
        raise ValueError(f"{name} must be exactly 5 letters, got {len(word)}: {word!r}")
    if not word.isalpha() or not word.islower() or not word.isascii():
        raise ValueError(f"{name} must be 5 lowercase letters a-z, got {word!r}")
    return word


def validate_feedback(feedback):
    """Raise ValueError unless *feedback* is 5 chars from {'g','y','x','b'}.

    'b' is accepted as an alias for 'x' (grey). Returns the normalised
    feedback string with 'b' replaced by 'x'.
    """
    if not isinstance(feedback, str):
        raise ValueError(f"feedback must be a string, got {type(feedback).__name__}")
    if len(feedback) != 5:
        raise ValueError(f"feedback must be exactly 5 characters, got {len(feedback)}: {feedback!r}")
    fb = feedback.lower()
    if any(c not in "gyxb" for c in fb):
        raise ValueError(
            "feedback must use only 'g' (green), 'y' (yellow) and 'x'/'b' (grey), "
            f"got {feedback!r}"
        )
    return fb.replace("b", "x")


def compute_feedback(guess, target):
    """Return the 5-char feedback ('g'/'y'/'x') for *guess* vs *target*.

    Greens are matched first; yellows are then matched against the
    target letters left unmatched, so duplicate letters are handled
    exactly like real Wordle.
    """
    validate_word(guess, "guess")
    validate_word(target, "target")
    result = ["x"] * 5
    remaining = Counter()
    for i, (g, t) in enumerate(zip(guess, target)):
        if g == t:
            result[i] = "g"
        else:
            remaining[t] += 1
    for i, g in enumerate(guess):
        if result[i] == "x" and remaining[g] > 0:
            result[i] = "y"
            remaining[g] -= 1
    return "".join(result)


def filter_candidates(candidates, guess, feedback):
    """Keep only candidates that would give *feedback* for *guess*."""
    validate_word(guess, "guess")
    fb = validate_feedback(feedback)
    return [w for w in candidates if compute_feedback(guess, w) == fb]


def _letter_frequencies(words):
    """Count of words containing each letter (once per word)."""
    freq = Counter()
    for w in words:
        for ch in set(w):
            freq[ch] += 1
    return freq


def suggest_next(candidates, all_words=None):
    """Pick the next guess from *all_words* (default: the word list).

    Chooses the guess minimising the expected number of candidates left
    after the feedback (i.e. maximising information). Ties are broken by
    preferring words that are themselves still possible answers, then by
    letter-frequency coverage (new distinct letters). Raises ValueError
    if *candidates* is empty.
    """
    if not candidates:
        raise ValueError("no candidates left — the guess/feedback history is contradictory")
    words = list(all_words) if all_words is not None else list(WORD_LIST)
    if not words:
        raise ValueError("no words to choose a guess from")
    freq = _letter_frequencies(candidates)
    candidate_set = set(candidates)
    best_word, best_key = None, None
    for guess in words:
        # Group the candidates by the feedback this guess would produce.
        groups = Counter(compute_feedback(guess, w) for w in candidates)
        n = len(candidates)
        # Expected remaining candidates = sum over groups of (size^2 / n).
        expected = sum(size * size for size in groups.values()) / n
        # Tie-breaks: prefer a word that is still a possible answer,
        # then one covering more frequent as-yet-unseen letters.
        coverage = sum(freq[ch] for ch in set(guess))
        key = (expected, 0 if guess in candidate_set else 1, -coverage)
        if best_key is None or key < best_key:
            best_key, best_word = key, guess
    return best_word


def solve(target, first_guess=FIRST_GUESS, max_guesses=MAX_GUESSES, word_list=None):
    """Play a full game against *target*; return the list of guesses made.

    Starts from *first_guess*, then each turn filters the candidates by
    the feedback and suggests the most informative next guess. Raises
    ValueError if the target is not a valid 5-letter word, if the target
    is not in the word list (it can never be found), or if the game is
    not solved within *max_guesses* guesses.
    """
    target = validate_word(target, "target")
    words = list(word_list) if word_list is not None else list(WORD_LIST)
    if target not in words:
        raise ValueError(f"target {target!r} is not in the word list, so it cannot be solved")
    first_guess = validate_word(first_guess, "first_guess")
    if first_guess not in words:
        raise ValueError(f"first guess {first_guess!r} is not in the word list")
    if max_guesses < 1:
        raise ValueError(f"max_guesses must be at least 1, got {max_guesses}")

    history = []
    candidates = list(words)
    guess = first_guess
    for _ in range(max_guesses):
        history.append(guess)
        feedback = compute_feedback(guess, target)
        if feedback == "ggggg":
            return history
        candidates = filter_candidates(candidates, guess, feedback)
        if not candidates:
            raise ValueError("no candidates left — contradictory feedback history")
        guess = suggest_next(candidates, words)
    raise ValueError(f"failed to solve {target!r} within {max_guesses} guesses")
