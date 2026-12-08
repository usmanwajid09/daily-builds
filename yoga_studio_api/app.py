"""Yoga studio sessions API (Flask, in-memory).

Sessions have a level, instructor, day and capacity; booking a full
session is a 409. Endpoints: POST/GET /sessions (?day=&level=&instructor=),
GET /sessions/<id>, POST /sessions/<id>/book, POST /sessions/<id>/cancel.
"""
from flask import Flask, jsonify, request

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
LEVELS = ["beginner", "intermediate", "advanced", "all"]


def create_app():
    app = Flask(__name__)
    app.config.update(SESSIONS={}, NEXT_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def public(s):
        return {"id": s["id"], "title": s["title"], "instructor": s["instructor"],
                "level": s["level"], "day": s["day"], "time": s["time"],
                "capacity": s["capacity"], "booked": list(s["booked"]),
                "spots_left": s["capacity"] - len(s["booked"])}

    def get_session(session_id):
        s = app.config["SESSIONS"].get(session_id)
        return (s, None) if s else (None, err(f"session {session_id} not found", 404))

    def member_name(data):
        if data is None:
            return None, err("request body must be a JSON object", 400)
        name = data.get("member_name")
        if not isinstance(name, str) or not name.strip():
            return None, err("member_name is required and must be a non-empty string", 400)
        return name.strip(), None

    @app.post("/sessions")
    def create_session():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        for field in ("title", "instructor", "time"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                return err(f"{field} is required and must be a non-empty string", 400)
        level = str(data.get("level", "all")).lower()
        if level not in LEVELS:
            return err(f"level must be one of {LEVELS}", 400)
        day = str(data.get("day", "")).lower()
        if day not in DAYS:
            return err(f"day must be one of {DAYS}", 400)
        capacity = data.get("capacity", 15)
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
            return err("capacity must be a positive integer", 400)
        session_id = app.config["NEXT_ID"]
        app.config["NEXT_ID"] += 1
        s = {"id": session_id, "title": data["title"].strip(),
             "instructor": data["instructor"].strip(), "level": level, "day": day,
             "time": data["time"].strip(), "capacity": capacity, "booked": []}
        app.config["SESSIONS"][session_id] = s
        return jsonify(public(s)), 201

    @app.get("/sessions")
    def list_sessions():
        sessions = sorted(app.config["SESSIONS"].values(),
                          key=lambda s: (DAYS.index(s["day"]), s["time"], s["id"]))
        day = request.args.get("day")
        if day is not None:
            if day.lower() not in DAYS:
                return err(f"day must be one of {DAYS}", 400)
            sessions = [s for s in sessions if s["day"] == day.lower()]
        level = request.args.get("level")
        if level is not None:
            if level.lower() not in LEVELS:
                return err(f"level must be one of {LEVELS}", 400)
            sessions = [s for s in sessions if s["level"] in (level.lower(), "all")]
        instructor = request.args.get("instructor")
        if instructor:
            sessions = [s for s in sessions if instructor.lower() in s["instructor"].lower()]
        return jsonify([public(s) for s in sessions])

    @app.get("/sessions/<int:session_id>")
    def fetch_session(session_id):
        s, failure = get_session(session_id)
        return failure or jsonify(public(s))

    @app.post("/sessions/<int:session_id>/book")
    def book(session_id):
        s, failure = get_session(session_id)
        if failure:
            return failure
        name, failure = member_name(body())
        if failure:
            return failure
        if any(name.lower() == m.lower() for m in s["booked"]):
            return err(f"{name} is already booked into this session", 409)
        if len(s["booked"]) >= s["capacity"]:
            return err("session is full", 409)
        s["booked"].append(name)
        return jsonify({"member_name": name, "status": "booked",
                        "spots_left": s["capacity"] - len(s["booked"])}), 201

    @app.post("/sessions/<int:session_id>/cancel")
    def cancel(session_id):
        s, failure = get_session(session_id)
        if failure:
            return failure
        name, failure = member_name(body())
        if failure:
            return failure
        match = next((m for m in s["booked"] if m.lower() == name.lower()), None)
        if not match:
            return err(f"{name} has no booking for this session", 404)
        s["booked"].remove(match)
        return jsonify({"member_name": match, "status": "cancelled",
                        "spots_left": s["capacity"] - len(s["booked"])})

    return app
