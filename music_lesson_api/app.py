"""Music lessons API (Flask, in-memory).

A teacher (or student) cannot have two active lessons in the same slot.
Endpoints: POST/GET /lessons (?teacher=&student=&instrument=&status=),
GET /lessons/<id>, POST /lessons/<id>/complete, POST /lessons/<id>/cancel.
"""
from flask import Flask, jsonify, request

INSTRUMENTS = ["piano", "guitar", "violin", "drums", "flute", "vocals", "cello", "saxophone"]
STATUSES = ["scheduled", "completed", "cancelled"]


def create_app():
    app = Flask(__name__)
    app.config.update(LESSONS={}, NEXT_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def get_lesson(lesson_id):
        lesson = app.config["LESSONS"].get(lesson_id)
        return (lesson, None) if lesson else (None, err(f"lesson {lesson_id} not found", 404))

    @app.post("/lessons")
    def create_lesson():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        for field in ("teacher", "student", "slot"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required and must be a non-empty string", 400)
        instrument = str(data.get("instrument", "")).lower()
        if instrument not in INSTRUMENTS:
            return err(f"instrument must be one of {INSTRUMENTS}", 400)
        duration = data.get("duration_minutes", 45)
        if not isinstance(duration, int) or isinstance(duration, bool) or not 15 <= duration <= 180:
            return err("duration_minutes must be an integer between 15 and 180", 400)
        teacher, student, slot = (data["teacher"].strip(), data["student"].strip(),
                                  data["slot"].strip())
        for other in app.config["LESSONS"].values():
            if other["status"] != "scheduled" or other["slot"] != slot:
                continue
            if other["teacher"].lower() == teacher.lower():
                return err(f"teacher {teacher} already has a lesson at {slot}", 409)
            if other["student"].lower() == student.lower():
                return err(f"student {student} already has a lesson at {slot}", 409)
        lesson_id = app.config["NEXT_ID"]
        app.config["NEXT_ID"] += 1
        lesson = {"id": lesson_id, "teacher": teacher, "student": student,
                  "instrument": instrument, "slot": slot,
                  "duration_minutes": duration, "status": "scheduled"}
        app.config["LESSONS"][lesson_id] = lesson
        return jsonify(dict(lesson)), 201

    @app.get("/lessons")
    def list_lessons():
        lessons = sorted(app.config["LESSONS"].values(), key=lambda l: (l["slot"], l["id"]))
        status = request.args.get("status")
        if status is not None:
            if status not in STATUSES:
                return err(f"status must be one of {STATUSES}", 400)
            lessons = [l for l in lessons if l["status"] == status]
        instrument = request.args.get("instrument")
        if instrument is not None:
            if instrument.lower() not in INSTRUMENTS:
                return err(f"instrument must be one of {INSTRUMENTS}", 400)
            lessons = [l for l in lessons if l["instrument"] == instrument.lower()]
        for param in ("teacher", "student"):
            value = request.args.get(param)
            if value:
                lessons = [l for l in lessons if value.lower() in l[param].lower()]
        return jsonify([dict(l) for l in lessons])

    @app.get("/lessons/<int:lesson_id>")
    def fetch_lesson(lesson_id):
        lesson, failure = get_lesson(lesson_id)
        return failure or jsonify(dict(lesson))

    def transition(lesson_id, target):
        lesson, failure = get_lesson(lesson_id)
        if failure:
            return failure
        if lesson["status"] != "scheduled":
            return err(f"cannot mark a {lesson['status']} lesson as {target}", 409)
        lesson["status"] = target
        return jsonify(dict(lesson))

    @app.post("/lessons/<int:lesson_id>/complete")
    def complete(lesson_id):
        return transition(lesson_id, "completed")

    @app.post("/lessons/<int:lesson_id>/cancel")
    def cancel(lesson_id):
        return transition(lesson_id, "cancelled")

    return app
