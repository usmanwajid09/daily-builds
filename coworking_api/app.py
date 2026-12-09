"""Coworking API (Flask, in-memory): desks/rooms and time bookings.

Endpoints: POST/GET /spaces, GET /spaces/<id>,
GET /spaces/<id>/availability?date=, POST/GET /bookings
(?space_id=&date=&status=), GET /bookings/<id>,
POST /bookings/<id>/cancel. Overlapping active bookings for the same
space and attendees above capacity are rejected.
"""
from datetime import datetime

from flask import Flask, jsonify, request

SPACE_KINDS = ("desk", "room")


def _parse_date(value):
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


def _parse_time(value):
    try:
        parsed = datetime.strptime(value, "%H:%M")
    except (TypeError, ValueError):
        return None
    return parsed.hour * 60 + parsed.minute


def create_app():
    app = Flask(__name__)
    app.config.update(SPACES={}, BOOKINGS={}, NEXT_SPACE_ID=1, NEXT_BOOKING_ID=1)

    def err(msg, status):
        return jsonify({"error": msg}), status

    def body():
        data = request.get_json(silent=True)
        return data if isinstance(data, dict) else None

    def get_space(space_id):
        space = app.config["SPACES"].get(space_id)
        return (space, None) if space else (None, err(f"space {space_id} not found", 404))

    def get_booking(booking_id):
        booking = app.config["BOOKINGS"].get(booking_id)
        return (booking, None) if booking else (None, err(f"booking {booking_id} not found", 404))

    @app.post("/spaces")
    def create_space():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required and must be a non-empty string", 400)
        name = name.strip()
        kind = data.get("kind", "desk")
        if kind not in SPACE_KINDS:
            return err(f"kind must be one of {list(SPACE_KINDS)}", 400)
        capacity = data.get("capacity", 1 if kind == "desk" else 4)
        if not isinstance(capacity, int) or isinstance(capacity, bool) or not 1 <= capacity <= 100:
            return err("capacity must be an integer between 1 and 100", 400)
        if any(s["name"].lower() == name.lower() for s in app.config["SPACES"].values()):
            return err(f"space '{name}' already exists", 409)
        space_id = app.config["NEXT_SPACE_ID"]
        app.config["NEXT_SPACE_ID"] += 1
        space = {"id": space_id, "name": name, "kind": kind, "capacity": capacity}
        app.config["SPACES"][space_id] = space
        return jsonify(dict(space)), 201

    @app.get("/spaces")
    def list_spaces():
        return jsonify([dict(s) for s in sorted(app.config["SPACES"].values(),
                                                key=lambda s: s["id"])])

    @app.get("/spaces/<int:space_id>")
    def fetch_space(space_id):
        space, failure = get_space(space_id)
        return failure or jsonify(dict(space))

    @app.get("/spaces/<int:space_id>/availability")
    def availability(space_id):
        space, failure = get_space(space_id)
        if failure:
            return failure
        date = request.args.get("date")
        if _parse_date(date) is None:
            return err("date query parameter is required and must be YYYY-MM-DD", 400)
        booked = [dict(b) for b in sorted(app.config["BOOKINGS"].values(), key=lambda b: b["start_time"])
                  if b["space_id"] == space_id and b["date"] == date and b["status"] == "active"]
        return jsonify({"space": dict(space), "date": date, "bookings": booked})

    @app.post("/bookings")
    def create_booking():
        data = body()
        if data is None:
            return err("request body must be a JSON object", 400)
        space_id = data.get("space_id")
        if not isinstance(space_id, int) or isinstance(space_id, bool):
            return err("space_id is required and must be an integer", 400)
        member = data.get("member_name")
        if not isinstance(member, str) or not member.strip():
            return err("member_name is required and must be a non-empty string", 400)
        date = data.get("date")
        if _parse_date(date) is None:
            return err("date is required and must be YYYY-MM-DD", 400)
        start, end = _parse_time(data.get("start_time")), _parse_time(data.get("end_time"))
        if start is None or end is None:
            return err("start_time and end_time are required and must be HH:MM (24-hour)", 400)
        if end <= start:
            return err("end_time must be after start_time", 400)
        attendees = data.get("attendees", 1)
        if not isinstance(attendees, int) or isinstance(attendees, bool) or attendees <= 0:
            return err("attendees must be a positive integer", 400)
        space, failure = get_space(space_id)
        if failure:
            return failure
        if attendees > space["capacity"]:
            return err(f"attendees ({attendees}) exceed capacity ({space['capacity']})", 409)
        for other in app.config["BOOKINGS"].values():
            if (other["space_id"] == space_id and other["date"] == date
                    and other["status"] == "active"):
                o_start, o_end = _parse_time(other["start_time"]), _parse_time(other["end_time"])
                if start < o_end and o_start < end:
                    return err("space already booked for an overlapping time", 409)
        booking_id = app.config["NEXT_BOOKING_ID"]
        app.config["NEXT_BOOKING_ID"] += 1
        booking = {"id": booking_id, "space_id": space_id, "member_name": member.strip(),
                   "date": date, "start_time": data["start_time"], "end_time": data["end_time"],
                   "attendees": attendees, "status": "active"}
        app.config["BOOKINGS"][booking_id] = booking
        return jsonify(dict(booking)), 201

    @app.get("/bookings")
    def list_bookings():
        items = sorted(app.config["BOOKINGS"].values(), key=lambda b: b["id"])
        raw = request.args.get("space_id")
        if raw is not None:
            try:
                space_id = int(raw)
            except ValueError:
                return err("space_id must be an integer", 400)
            items = [b for b in items if b["space_id"] == space_id]
        for field in ("date", "status"):
            value = request.args.get(field)
            if value is not None:
                if field == "status" and value not in ("active", "cancelled"):
                    return err("status must be active or cancelled", 400)
                items = [b for b in items if b[field] == value]
        return jsonify([dict(b) for b in items])

    @app.get("/bookings/<int:booking_id>")
    def fetch_booking(booking_id):
        booking, failure = get_booking(booking_id)
        return failure or jsonify(dict(booking))

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        booking, failure = get_booking(booking_id)
        if failure:
            return failure
        if booking["status"] != "active":
            return err(f"cannot cancel a {booking['status']} booking", 409)
        booking["status"] = "cancelled"
        return jsonify(dict(booking))

    return app
