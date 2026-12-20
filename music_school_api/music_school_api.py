"""Music school API: group lessons, teacher/room clashes, enrolments."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
INSTRUMENTS = {"piano", "guitar", "violin", "drums", "flute", "voice", "cello"}
LEVELS = {"beginner", "intermediate", "advanced"}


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


def create_app():
    app = Flask(__name__)
    lessons, enrolments = {}, {}
    counters = {"lesson": 0, "enrolment": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def taken(lid):
        return sum(1 for e in enrolments.values()
                   if e["lesson_id"] == lid and e["status"] == "confirmed")

    def view(lesson):
        t = taken(lesson["id"])
        return {**lesson, "enrolled": t, "places_left": lesson["capacity"] - t}

    @app.post("/lessons")
    def create_lesson():
        data = request.get_json(silent=True) or {}
        for field in ("title", "teacher", "room"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required", 400)
        instrument = data.get("instrument")
        if instrument not in INSTRUMENTS:
            return err(f"instrument must be one of {sorted(INSTRUMENTS)}", 400)
        level = data.get("level", "beginner")
        if level not in LEVELS:
            return err("level must be beginner, intermediate or advanced", 400)
        if not _valid_date(data.get("date")):
            return err("date must be YYYY-MM-DD", 400)
        start, dur = data.get("start_hour"), data.get("duration_hours", 1)
        if not _is_int(start) or not 8 <= start <= 20:
            return err("start_hour must be 8-20", 400)
        if not _is_int(dur) or not 1 <= dur <= 3:
            return err("duration_hours must be 1-3", 400)
        if start + dur > 21:
            return err("lesson must finish by 21:00", 400)
        capacity = data.get("capacity")
        if not _is_int(capacity) or not 1 <= capacity <= 20:
            return err("capacity must be 1-20", 400)
        price = data.get("price")
        if not _is_num(price) or price <= 0:
            return err("price must be positive", 400)
        for other in lessons.values():
            overlap = (other["date"] == data["date"]
                       and start < other["start_hour"] + other["duration_hours"]
                       and other["start_hour"] < start + dur)
            if overlap and other["teacher"].lower() == data["teacher"].strip().lower():
                return err("teacher already teaching then", 409)
            if overlap and other["room"].lower() == data["room"].strip().lower():
                return err("room already in use then", 409)
        counters["lesson"] += 1
        lesson = {"id": counters["lesson"], "title": data["title"].strip(),
                  "teacher": data["teacher"].strip(),
                  "room": data["room"].strip(), "instrument": instrument,
                  "level": level, "date": data["date"], "start_hour": start,
                  "duration_hours": dur, "capacity": capacity,
                  "price": round(float(price), 2)}
        lessons[lesson["id"]] = lesson
        return jsonify(view(lesson)), 201

    @app.get("/lessons")
    def list_lessons():
        items = list(lessons.values())
        for key in ("teacher", "room", "instrument", "level", "date"):
            val = request.args.get(key)
            if val is not None:
                items = [l for l in items if str(l[key]).lower() == val.lower()]
        items.sort(key=lambda l: (l["date"], l["start_hour"]))
        return jsonify({"lessons": [view(l) for l in items]})

    @app.get("/lessons/<int:lesson_id>")
    def get_lesson(lesson_id):
        lesson = lessons.get(lesson_id)
        return jsonify(view(lesson)) if lesson else err("lesson not found", 404)

    @app.post("/enrolments")
    def create_enrolment():
        data = request.get_json(silent=True) or {}
        lid = data.get("lesson_id")
        if not _is_int(lid):
            return err("lesson_id must be an integer", 400)
        lesson = lessons.get(lid)
        if not lesson:
            return err("lesson not found", 404)
        student = data.get("student")
        if not isinstance(student, str) or not student.strip():
            return err("student is required", 400)
        age = data.get("age")
        if age is not None and (not _is_int(age) or not 4 <= age <= 99):
            return err("age must be 4-99", 400)
        brings_instrument = data.get("brings_instrument", False)
        if not isinstance(brings_instrument, bool):
            return err("brings_instrument must be a boolean", 400)
        if any(e["lesson_id"] == lid and e["status"] == "confirmed"
               and e["student"].lower() == student.strip().lower()
               for e in enrolments.values()):
            return err("student already enrolled in this lesson", 409)
        if taken(lid) >= lesson["capacity"]:
            return err("lesson is full", 409)
        counters["enrolment"] += 1
        e = {"id": counters["enrolment"], "lesson_id": lid,
             "student": student.strip(), "age": age,
             "brings_instrument": brings_instrument,
             "total": lesson["price"], "status": "confirmed"}
        enrolments[e["id"]] = e
        return jsonify(e), 201

    @app.get("/enrolments")
    def list_enrolments():
        items = list(enrolments.values())
        lid = request.args.get("lesson_id", type=int)
        if lid is not None:
            items = [e for e in items if e["lesson_id"] == lid]
        status = request.args.get("status")
        if status is not None:
            items = [e for e in items if e["status"] == status.lower()]
        return jsonify({"enrolments": items})

    @app.get("/enrolments/<int:enrolment_id>")
    def get_enrolment(enrolment_id):
        e = enrolments.get(enrolment_id)
        return jsonify(e) if e else err("enrolment not found", 404)

    @app.post("/enrolments/<int:enrolment_id>/cancel")
    def cancel_enrolment(enrolment_id):
        e = enrolments.get(enrolment_id)
        if not e:
            return err("enrolment not found", 404)
        if e["status"] == "cancelled":
            return err("enrolment already cancelled", 409)
        e["status"] = "cancelled"
        return jsonify(e)

    @app.get("/revenue")
    def revenue():
        conf = [e for e in enrolments.values() if e["status"] == "confirmed"]
        by_instrument, by_teacher = {}, {}
        for e in conf:
            lesson = lessons[e["lesson_id"]]
            by_instrument[lesson["instrument"]] = round(
                by_instrument.get(lesson["instrument"], 0) + e["total"], 2)
            by_teacher[lesson["teacher"]] = round(
                by_teacher.get(lesson["teacher"], 0) + e["total"], 2)
        return jsonify({
            "total_revenue": round(sum(e["total"] for e in conf), 2),
            "enrolments": len(conf),
            "students": len({e["student"].lower() for e in conf}),
            "by_lesson": {str(l["id"]): round(sum(
                e["total"] for e in conf if e["lesson_id"] == l["id"]), 2)
                for l in lessons.values()},
            "by_instrument": by_instrument, "by_teacher": by_teacher})

    return app
