"""Equestrian API: horses, riding lessons, arena bookings (Flask).

A horse declares the heaviest rider it can carry and the minimum rider
level it suits (a beginner-safe horse suits everyone; a hot advanced
horse needs an advanced rider).  Booking a lesson checks suitability
and that neither the arena nor the horse is already busy at an
overlapping time on that date; clashes and unsuitable pairings are 409.
Cancelling a lesson frees its slot and removes it from revenue.
"""

import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TIME_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
LEVELS = {"beginner": 0, "intermediate": 1, "advanced": 2}


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _valid_date(v):
    if not isinstance(v, str) or not DATE_RE.match(v):
        return False
    try:
        date.fromisoformat(v)
        return True
    except ValueError:
        return False


def _minutes(v):
    """'HH:MM' -> minutes since midnight, or None if malformed."""
    if not isinstance(v, str):
        return None
    m = TIME_RE.match(v)
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def create_app():
    app = Flask(__name__)
    horses, lessons = {}, {}
    counters = {"horse": 0, "lesson": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    @app.errorhandler(404)
    def not_found(_):
        return err("not found", 404)

    @app.post("/horses")
    def create_horse():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("name"), str) or not data["name"].strip():
            return err("name is required", 400)
        age = data.get("age_years")
        if not _is_num(age) or not 1 <= age <= 40:
            return err("age_years must be between 1 and 40", 400)
        max_weight = data.get("max_rider_weight_kg")
        if not _is_num(max_weight) or not 30 <= max_weight <= 150:
            return err("max_rider_weight_kg must be between 30 and 150", 400)
        level = data.get("level", "beginner")
        if level not in LEVELS:
            return err(f"level must be one of {sorted(LEVELS)}", 400)
        price = data.get("price_per_hour", 40.0)
        if not _is_num(price) or price <= 0:
            return err("price_per_hour must be positive", 400)
        breed = data.get("breed", "")
        if not isinstance(breed, str):
            return err("breed must be a string", 400)
        if any(h["name"].lower() == data["name"].strip().lower()
               for h in horses.values()):
            return err("horse already exists", 409)
        counters["horse"] += 1
        horse = {"id": counters["horse"], "name": data["name"].strip(),
                 "breed": breed.strip(), "age_years": float(age),
                 "max_rider_weight_kg": float(max_weight), "level": level,
                 "price_per_hour": round(float(price), 2)}
        horses[horse["id"]] = horse
        return jsonify(horse), 201

    @app.get("/horses")
    def list_horses():
        return jsonify({"horses": list(horses.values())})

    @app.get("/horses/<int:horse_id>")
    def get_horse(horse_id):
        if horse_id not in horses:
            return err("horse not found", 404)
        return jsonify(horses[horse_id])

    @app.post("/lessons")
    def create_lesson():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("rider_name"), str) \
                or not data["rider_name"].strip():
            return err("rider_name is required", 400)
        weight = data.get("rider_weight_kg")
        if not _is_num(weight) or not 20 <= weight <= 200:
            return err("rider_weight_kg must be between 20 and 200", 400)
        rider_level = data.get("rider_level", "beginner")
        if rider_level not in LEVELS:
            return err(f"rider_level must be one of {sorted(LEVELS)}", 400)
        horse_id = data.get("horse_id")
        if not _is_int(horse_id):
            return err("horse_id is required", 400)
        if horse_id not in horses:
            return err("horse not found", 404)
        if not isinstance(data.get("arena"), str) or not data["arena"].strip():
            return err("arena is required", 400)
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        start = _minutes(data.get("start_time"))
        if start is None:
            return err("start_time must be HH:MM (24h)", 400)
        duration = data.get("duration_minutes", 60)
        if not _is_int(duration) or not 15 <= duration <= 240 \
                or duration % 15:
            return err("duration_minutes must be a multiple of 15 "
                       "between 15 and 240", 400)
        if start + duration > 24 * 60:
            return err("lesson must end by midnight", 400)
        horse = horses[horse_id]
        if weight > horse["max_rider_weight_kg"]:
            return err(f"rider is too heavy for {horse['name']}: "
                       f"max {horse['max_rider_weight_kg']:g} kg", 409)
        if LEVELS[rider_level] < LEVELS[horse["level"]]:
            article = "an" if horse["level"][0] in "aeiou" else "a"
            return err(f"{horse['name']} needs {article} "
                       f"{horse['level']} rider, "
                       f"not {rider_level}", 409)
        arena = data["arena"].strip()
        for other in lessons.values():
            if other["status"] != "confirmed" or other["date"] != data["date"]:
                continue
            o_start = _minutes(other["start_time"])
            if start >= o_start + other["duration_minutes"] \
                    or o_start >= start + duration:
                continue  # no time overlap
            if other["arena"].lower() == arena.lower():
                return err(f"arena {arena} is already booked at that time",
                           409)
            if other["horse_id"] == horse_id:
                return err(f"{horse['name']} already has a lesson then", 409)
        counters["lesson"] += 1
        lesson = {"id": counters["lesson"],
                  "rider_name": data["rider_name"].strip(),
                  "rider_weight_kg": float(weight),
                  "rider_level": rider_level, "horse_id": horse_id,
                  "horse_name": horse["name"], "arena": arena,
                  "date": data["date"], "start_time": data["start_time"],
                  "duration_minutes": duration,
                  "price": round(horse["price_per_hour"] * duration / 60, 2),
                  "status": "confirmed"}
        lessons[lesson["id"]] = lesson
        return jsonify(lesson), 201

    @app.get("/lessons")
    def list_lessons():
        return jsonify({"lessons": list(lessons.values())})

    @app.get("/lessons/<int:lesson_id>")
    def get_lesson(lesson_id):
        if lesson_id not in lessons:
            return err("lesson not found", 404)
        return jsonify(lessons[lesson_id])

    @app.post("/lessons/<int:lesson_id>/cancel")
    def cancel_lesson(lesson_id):
        if lesson_id not in lessons:
            return err("lesson not found", 404)
        lesson = lessons[lesson_id]
        if lesson["status"] == "cancelled":
            return err("lesson already cancelled", 409)
        lesson["status"] = "cancelled"
        return jsonify(lesson)

    @app.get("/summary")
    def summary():
        confirmed = [l for l in lessons.values()
                     if l["status"] == "confirmed"]
        return jsonify({
            "horses": len(horses),
            "lessons": len(confirmed),
            "cancelled_lessons": len(lessons) - len(confirmed),
            "lesson_minutes": sum(l["duration_minutes"] for l in confirmed),
            "revenue": round(sum(l["price"] for l in confirmed), 2),
        })

    return app
