"""Flask vocabulary trainer API with SM-2 spaced repetition.

In-memory store, fresh for each app instance (nothing is written to
disk). All responses are JSON. Endpoints:

- ``POST /words`` — add a word (``{"word": str, "translation": str,
  "language": str?, "example": str?}``). Adding the same word twice in
  one language returns 409.
- ``GET /words`` — list words; ``?language=`` and ``?due=true`` filters
- ``GET /words/due`` — words whose ``next_review`` is today or earlier,
  earliest review date first
- ``GET /words/<id>`` — fetch one word
- ``PUT /words/<id>`` — update translation / example / language
- ``DELETE /words/<id>`` — delete a word
- ``POST /words/<id>/review`` — record a review (``{"quality": 0-5}``).
  Scheduling follows SM-2: a correct review (quality >= 3) grows the
  interval 1 day, then 6 days, then interval * ease factor; a failed
  review resets repetitions to 0 and the interval to 1 day. The ease
  factor starts at 2.5, never drops below 1.3, and ``next_review`` is
  today + interval days.
- ``GET /stats`` — total words, due words, words reviewed at least once,
  words mastered (3+ successful repetitions in a row)

A word is ``{"id": int, "word": str, "translation": str,
"language": str, "example": str, "repetitions": int,
"interval_days": int, "ease_factor": float, "next_review": str
"YYYY-MM-DD", "reviews": int}``.
"""
from datetime import date, timedelta

from flask import Flask, jsonify, request


def create_app():
    """Return a Flask app with a fresh, empty in-memory vocabulary store."""
    app = Flask(__name__)
    state = {"words": {}, "next_id": 1}

    def error(message, code):
        return jsonify({"error": message}), code

    def _apply_review(word, quality):
        if quality >= 3:
            if word["repetitions"] == 0:
                word["interval_days"] = 1
            elif word["repetitions"] == 1:
                word["interval_days"] = 6
            else:
                word["interval_days"] = max(
                    1, round(word["interval_days"] * word["ease_factor"]))
            word["repetitions"] += 1
        else:
            word["repetitions"] = 0
            word["interval_days"] = 1
        ease = word["ease_factor"] + (
            0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))
        word["ease_factor"] = round(max(1.3, ease), 2)
        word["next_review"] = (
            date.today() + timedelta(days=word["interval_days"])).isoformat()
        word["reviews"] += 1
        return word

    @app.route("/words", methods=["POST"])
    def add_word():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON body required", 400)
        word_text = data.get("word")
        translation = data.get("translation")
        if not isinstance(word_text, str) or not word_text.strip():
            return error("word is required and must be a non-empty string", 400)
        if not isinstance(translation, str) or not translation.strip():
            return error("translation is required and must be a non-empty string", 400)
        language = data.get("language", "en")
        example = data.get("example", "")
        if not isinstance(language, str) or not language.strip():
            return error("language must be a non-empty string", 400)
        if not isinstance(example, str):
            return error("example must be a string", 400)
        for existing in state["words"].values():
            if (existing["word"].strip().lower() == word_text.strip().lower()
                    and existing["language"] == language.strip().lower()):
                return error(
                    f"word {word_text!r} already exists for language "
                    f"{language.strip().lower()}", 409)
        word = {
            "id": state["next_id"],
            "word": word_text.strip(),
            "translation": translation.strip(),
            "language": language.strip().lower(),
            "example": example,
            "repetitions": 0,
            "interval_days": 0,
            "ease_factor": 2.5,
            "next_review": date.today().isoformat(),
            "reviews": 0,
        }
        state["words"][word["id"]] = word
        state["next_id"] += 1
        return jsonify(word), 201

    @app.route("/words", methods=["GET"])
    def list_words():
        words = list(state["words"].values())
        language = request.args.get("language")
        if language:
            words = [w for w in words if w["language"] == language.lower()]
        if request.args.get("due") == "true":
            today = date.today().isoformat()
            words = [w for w in words if w["next_review"] <= today]
        return jsonify(words)

    @app.route("/words/due", methods=["GET"])
    def due_words():
        today = date.today().isoformat()
        due = [w for w in state["words"].values() if w["next_review"] <= today]
        due.sort(key=lambda w: (w["next_review"], w["id"]))
        return jsonify(due)

    @app.route("/words/<int:word_id>", methods=["GET"])
    def get_word(word_id):
        word = state["words"].get(word_id)
        if word is None:
            return error(f"word {word_id} not found", 404)
        return jsonify(word)

    @app.route("/words/<int:word_id>", methods=["PUT"])
    def update_word(word_id):
        word = state["words"].get(word_id)
        if word is None:
            return error(f"word {word_id} not found", 404)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON body required", 400)
        for field in ("translation", "example", "language"):
            if field in data:
                value = data[field]
                if not isinstance(value, str) or not value.strip():
                    return error(f"{field} must be a non-empty string", 400)
                word[field] = (value.strip().lower()
                               if field == "language" else value.strip())
        return jsonify(word)

    @app.route("/words/<int:word_id>", methods=["DELETE"])
    def delete_word(word_id):
        if word_id not in state["words"]:
            return error(f"word {word_id} not found", 404)
        del state["words"][word_id]
        return jsonify({"deleted": word_id})

    @app.route("/words/<int:word_id>/review", methods=["POST"])
    def review_word(word_id):
        word = state["words"].get(word_id)
        if word is None:
            return error(f"word {word_id} not found", 404)
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("JSON body required", 400)
        quality = data.get("quality")
        if (not isinstance(quality, int) or isinstance(quality, bool)
                or quality < 0 or quality > 5):
            return error("quality is required and must be an integer from 0 to 5", 400)
        return jsonify(_apply_review(word, quality))

    @app.route("/stats", methods=["GET"])
    def stats():
        words = list(state["words"].values())
        today = date.today().isoformat()
        return jsonify({
            "total_words": len(words),
            "due_words": sum(1 for w in words if w["next_review"] <= today),
            "reviewed_words": sum(1 for w in words if w["reviews"] > 0),
            "mastered_words": sum(1 for w in words if w["repetitions"] >= 3),
        })

    return app
