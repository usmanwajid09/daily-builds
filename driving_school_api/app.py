"""REST driving-school API built with Flask.

In-memory store, fresh for each app instance. Endpoints:
- POST/GET /instructors, GET /instructors/<id>
- POST/GET /students, GET /students/<id>, GET /students/<id>/progress
- POST/GET /lessons, GET /lessons/<id>
- POST /lessons/<id>/complete, POST /lessons/<id>/cancel
Overlapping lessons for the same instructor or student return 409.
"""
import re
from datetime import datetime

from flask import Flask, jsonify, request

_TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
TRANSMISSIONS = ("manual", "automatic", "both")


def create_app():
    app = Flask(__name__)
    app.config.update(INSTRUCTORS={}, STUDENTS={}, LESSONS={},
                      NEXT_INSTRUCTOR_ID=1, NEXT_STUDENT_ID=1, NEXT_LESSON_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def valid_date(v):
        if not isinstance(v, str):
            return False
        try:
            datetime.strptime(v, "%Y-%m-%d")
            return True
        except ValueError:
            return False

    def minutes(t):
        h, m = t.split(":")
        return int(h) * 60 + int(m)

    def lookup(store, key, label):
        obj = app.config[store].get(key)
        return (obj, None) if obj else (None, err(f"{label} {key} not found", 404))

    def require_name(data):
        name = data.get("name")
        return name.strip() if isinstance(name, str) and name.strip() else None

    @app.post("/instructors")
    def create_instructor():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        name = require_name(data)
        if not name:
            return err("name is required and must be a non-empty string", 400)
        licence = data.get("licence_number")
        if not isinstance(licence, str) or not licence.strip():
            return err("licence_number is required and must be a non-empty string", 400)
        licence = licence.strip()
        if any(i["licence_number"] == licence for i in app.config["INSTRUCTORS"].values()):
            return err(f"instructor with licence_number '{licence}' already exists", 409)
        transmission = data.get("transmission", "both")
        if transmission not in TRANSMISSIONS:
            return err(f"transmission must be one of {list(TRANSMISSIONS)}", 400)
        iid = app.config["NEXT_INSTRUCTOR_ID"]
        app.config["NEXT_INSTRUCTOR_ID"] += 1
        instructor = {"id": iid, "name": name, "licence_number": licence,
                      "transmission": transmission}
        app.config["INSTRUCTORS"][iid] = instructor
        return jsonify(instructor), 201

    @app.get("/instructors")
    def list_instructors():
        return jsonify(sorted(app.config["INSTRUCTORS"].values(), key=lambda x: x["id"]))

    @app.get("/instructors/<int:instructor_id>")
    def fetch_instructor(instructor_id):
        obj, e = lookup("INSTRUCTORS", instructor_id, "instructor")
        return e if e else jsonify(obj)

    @app.post("/students")
    def create_student():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        name = require_name(data)
        if not name:
            return err("name is required and must be a non-empty string", 400)
        required = data.get("required_lessons", 10)
        if not isinstance(required, int) or isinstance(required, bool) or required <= 0:
            return err("required_lessons must be a positive integer", 400)
        sid = app.config["NEXT_STUDENT_ID"]
        app.config["NEXT_STUDENT_ID"] += 1
        student = {"id": sid, "name": name, "required_lessons": required}
        app.config["STUDENTS"][sid] = student
        return jsonify(student), 201

    @app.get("/students")
    def list_students():
        return jsonify(sorted(app.config["STUDENTS"].values(), key=lambda x: x["id"]))

    @app.get("/students/<int:student_id>")
    def fetch_student(student_id):
        obj, e = lookup("STUDENTS", student_id, "student")
        return e if e else jsonify(obj)

    @app.get("/students/<int:student_id>/progress")
    def progress(student_id):
        student, e = lookup("STUDENTS", student_id, "student")
        if e:
            return e
        completed = sum(1 for l in app.config["LESSONS"].values()
                        if l["student_id"] == student_id and l["status"] == "completed")
        required = student["required_lessons"]
        return jsonify({"student_id": student_id, "completed_lessons": completed,
                        "required_lessons": required,
                        "remaining_lessons": max(required - completed, 0),
                        "percent_complete": round(min(completed, required) / required * 100, 1),
                        "ready_for_test": completed >= required})

    @app.post("/lessons")
    def create_lesson():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        for field, store, label in (("instructor_id", "INSTRUCTORS", "instructor"),
                                    ("student_id", "STUDENTS", "student")):
            value = data.get(field)
            if not isinstance(value, int) or isinstance(value, bool):
                return err(f"{field} is required and must be an integer", 400)
            _, e = lookup(store, value, label)
            if e:
                return e
        if not valid_date(data.get("date")):
            return err("date is required and must be a valid YYYY-MM-DD date", 400)
        start = data.get("start_time")
        if not isinstance(start, str) or not _TIME_RE.match(start):
            return err("start_time is required and must be HH:MM (24-hour)", 400)
        duration = data.get("duration_minutes", 60)
        if not isinstance(duration, int) or isinstance(duration, bool) or not 15 <= duration <= 240:
            return err("duration_minutes must be an integer between 15 and 240", 400)
        begin, end = minutes(start), minutes(start) + duration
        if end > 24 * 60:
            return err("lesson must end by midnight", 400)
        for lesson in app.config["LESSONS"].values():
            if lesson["date"] != data["date"] or lesson["status"] == "cancelled":
                continue
            other_begin = minutes(lesson["start_time"])
            if begin < other_begin + lesson["duration_minutes"] and other_begin < end:
                if lesson["instructor_id"] == data["instructor_id"]:
                    return err("instructor already has a lesson overlapping this slot", 409)
                if lesson["student_id"] == data["student_id"]:
                    return err("student already has a lesson overlapping this slot", 409)
        lid = app.config["NEXT_LESSON_ID"]
        app.config["NEXT_LESSON_ID"] += 1
        lesson = {"id": lid, "instructor_id": data["instructor_id"],
                  "student_id": data["student_id"], "date": data["date"],
                  "start_time": start, "duration_minutes": duration, "status": "scheduled"}
        app.config["LESSONS"][lid] = lesson
        return jsonify(lesson), 201

    @app.get("/lessons")
    def list_lessons():
        lessons = sorted(app.config["LESSONS"].values(),
                         key=lambda x: (x["date"], x["start_time"], x["id"]))
        for param in ("instructor_id", "student_id"):
            raw = request.args.get(param)
            if raw is not None:
                try:
                    value = int(raw)
                except ValueError:
                    return err(f"{param} must be an integer", 400)
                lessons = [l for l in lessons if l[param] == value]
        if request.args.get("date") is not None:
            if not valid_date(request.args["date"]):
                return err("date must be a valid YYYY-MM-DD date", 400)
            lessons = [l for l in lessons if l["date"] == request.args["date"]]
        return jsonify(lessons)

    @app.get("/lessons/<int:lesson_id>")
    def fetch_lesson(lesson_id):
        obj, e = lookup("LESSONS", lesson_id, "lesson")
        return e if e else jsonify(obj)

    def transition(lesson_id, target):
        lesson, e = lookup("LESSONS", lesson_id, "lesson")
        if e:
            return e
        if lesson["status"] != "scheduled":
            return err(f"lesson in status '{lesson['status']}' cannot be {target}", 409)
        lesson["status"] = target
        return jsonify(lesson)

    @app.post("/lessons/<int:lesson_id>/complete")
    def complete(lesson_id):
        return transition(lesson_id, "completed")

    @app.post("/lessons/<int:lesson_id>/cancel")
    def cancel(lesson_id):
        return transition(lesson_id, "cancelled")

    return app
