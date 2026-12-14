"""Escape room API: rooms, slot bookings, team validation, leaderboard.

In-memory store. A booking occupies its room for the room's duration
from the start time; overlapping bookings on the same room clash (409).
Finished teams record whether they escaped and in how many minutes;
the leaderboard ranks the fastest escapes.
"""
from datetime import date

from flask import Flask, jsonify, request

DIFFICULTIES = ("easy", "medium", "hard", "expert")


def _error(message, status):
    return jsonify({"error": message}), status


def _body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _clean_str(value):
    return value.strip() if isinstance(value, str) and value.strip() else None


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_time(value):
    """'HH:MM' -> minutes since midnight, or None if invalid."""
    if not isinstance(value, str):
        return None
    parts = value.strip().split(":")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        return None
    hours, minutes = int(parts[0]), int(parts[1])
    if not (0 <= hours <= 23 and 0 <= minutes <= 59):
        return None
    return hours * 60 + minutes


def _fmt(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def create_app():
    """Create the Flask app with a fresh in-memory store."""
    app = Flask(__name__)
    rooms, bookings = {}, {}
    counters = {"room": 0, "booking": 0}

    @app.post("/rooms")
    def create_room():
        data = _body()
        if data is None:
            return _error("JSON object body required", 400)
        name = _clean_str(data.get("name"))
        capacity = data.get("capacity")
        difficulty = data.get("difficulty", "medium")
        duration = data.get("duration_minutes", 60)
        price = data.get("price_per_person")
        if name is None:
            return _error("name must be a non-empty string", 400)
        if not _is_int(capacity) or not 1 <= capacity <= 20:
            return _error("capacity must be an integer 1-20", 400)
        if difficulty not in DIFFICULTIES:
            return _error(f"difficulty must be one of {', '.join(DIFFICULTIES)}", 400)
        if not _is_int(duration) or not 15 <= duration <= 180:
            return _error("duration_minutes must be an integer 15-180", 400)
        if price is not None and (not _is_number(price) or price <= 0):
            return _error("price_per_person must be a positive number", 400)
        if any(r["name"].lower() == name.lower() for r in rooms.values()):
            return _error(f"room {name!r} already exists", 409)
        counters["room"] += 1
        room = {"id": counters["room"], "name": name, "capacity": capacity,
                "difficulty": difficulty, "duration_minutes": duration,
                "price_per_person": price}
        rooms[room["id"]] = room
        return jsonify(room), 201

    @app.get("/rooms")
    def list_rooms():
        difficulty = request.args.get("difficulty")
        if difficulty is not None and difficulty not in DIFFICULTIES:
            return _error(f"difficulty must be one of {', '.join(DIFFICULTIES)}", 400)
        result = list(rooms.values())
        if difficulty:
            result = [r for r in result if r["difficulty"] == difficulty]
        return jsonify(result)

    @app.get("/rooms/<int:room_id>")
    def get_room(room_id):
        room = rooms.get(room_id)
        return jsonify(room) if room else _error("room not found", 404)

    def _public(booking):
        return {k: v for k, v in booking.items() if not k.startswith("_")}

    @app.post("/bookings")
    def create_booking():
        data = _body()
        if data is None:
            return _error("JSON object body required", 400)
        room_id = data.get("room_id")
        team = _clean_str(data.get("team_name"))
        team_size = data.get("team_size")
        if not _is_int(room_id):
            return _error("room_id must be an integer", 400)
        if team is None:
            return _error("team_name must be a non-empty string", 400)
        room = rooms.get(room_id)
        if room is None:
            return _error("room not found", 404)
        if not _is_int(team_size) or team_size < 1:
            return _error("team_size must be a positive integer", 400)
        if team_size > room["capacity"]:
            return _error(f"room holds {room['capacity']}, team is {team_size}", 400)
        day = data.get("date", date.today().isoformat())
        try:
            date.fromisoformat(day)
        except (TypeError, ValueError):
            return _error("date must be YYYY-MM-DD", 400)
        start = _parse_time(data.get("start_time"))
        if start is None:
            return _error("start_time must be HH:MM", 400)
        end = start + room["duration_minutes"]
        if end > 24 * 60:
            return _error("booking would run past midnight", 400)
        for other in bookings.values():
            if (other["room_id"] == room_id and other["date"] == day
                    and other["status"] in ("booked", "completed")
                    and start < other["_end"] and other["_start"] < end):
                return _error(f"room already booked "
                              f"{other['start_time']}-{other['end_time']} that day", 409)
        counters["booking"] += 1
        price = room["price_per_person"]
        booking = {"id": counters["booking"], "room_id": room_id,
                   "room_name": room["name"], "team_name": team,
                   "team_size": team_size, "date": day,
                   "start_time": _fmt(start), "end_time": _fmt(end),
                   "status": "booked", "escaped": None,
                   "completion_minutes": None,
                   "total_price": round(team_size * price, 2) if price else None,
                   "_start": start, "_end": end}
        bookings[booking["id"]] = booking
        return jsonify(_public(booking)), 201

    @app.get("/bookings")
    def list_bookings():
        day, room_id = request.args.get("date"), request.args.get("room_id")
        if room_id is not None and not room_id.isdigit():
            return _error("room_id must be an integer", 400)
        result = list(bookings.values())
        if day:
            result = [b for b in result if b["date"] == day]
        if room_id is not None:
            result = [b for b in result if b["room_id"] == int(room_id)]
        return jsonify([_public(b) for b in result])

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        booking = bookings.get(booking_id)
        return jsonify(_public(booking)) if booking else _error("booking not found", 404)

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        booking = bookings.get(booking_id)
        if booking is None:
            return _error("booking not found", 404)
        if booking["status"] != "booked":
            return _error(f"booking is {booking['status']}, cannot cancel", 409)
        booking["status"] = "cancelled"
        return jsonify(_public(booking))

    @app.post("/bookings/<int:booking_id>/complete")
    def complete_booking(booking_id):
        booking = bookings.get(booking_id)
        if booking is None:
            return _error("booking not found", 404)
        if booking["status"] != "booked":
            return _error(f"booking is {booking['status']}, cannot complete", 409)
        data = _body()
        if data is None:
            return _error("JSON object body required", 400)
        escaped = data.get("escaped")
        minutes = data.get("completion_minutes")
        if not isinstance(escaped, bool):
            return _error("escaped must be true or false", 400)
        duration = rooms[booking["room_id"]]["duration_minutes"]
        if escaped:
            if not _is_number(minutes) or not 0 < minutes <= duration:
                return _error(f"completion_minutes must be 1-{duration} "
                              f"for an escaped team", 400)
        elif minutes is not None and (not _is_number(minutes)
                                      or not 0 < minutes <= duration):
            return _error(f"completion_minutes must be 1-{duration}", 400)
        booking["status"] = "completed"
        booking["escaped"] = escaped
        booking["completion_minutes"] = minutes if escaped else (minutes or duration)
        return jsonify(_public(booking))

    def leaderboard(room_id=None):
        entries = [b for b in bookings.values()
                   if b["status"] == "completed" and b["escaped"]
                   and (room_id is None or b["room_id"] == room_id)]
        entries.sort(key=lambda b: b["completion_minutes"])
        return [{"rank": i + 1, "team_name": b["team_name"],
                 "room_id": b["room_id"], "room_name": b["room_name"],
                 "team_size": b["team_size"], "date": b["date"],
                 "completion_minutes": b["completion_minutes"]}
                for i, b in enumerate(entries)]

    @app.get("/leaderboard")
    def get_leaderboard():
        room_id, limit = request.args.get("room_id"), request.args.get("limit")
        if room_id is not None and not room_id.isdigit():
            return _error("room_id must be an integer", 400)
        if limit is not None and (not limit.isdigit() or int(limit) < 1):
            return _error("limit must be a positive integer", 400)
        result = leaderboard(int(room_id) if room_id else None)
        return jsonify(result[:int(limit)] if limit else result)

    @app.get("/rooms/<int:room_id>/leaderboard")
    def room_leaderboard(room_id):
        if room_id not in rooms:
            return _error("room not found", 404)
        return jsonify(leaderboard(room_id))

    @app.get("/stats")
    def stats():
        completed = [b for b in bookings.values() if b["status"] == "completed"]
        escaped = [b for b in completed if b["escaped"]]
        return jsonify({
            "rooms": len(rooms), "bookings": len(bookings),
            "completed": len(completed), "escaped": len(escaped),
            "escape_rate": round(len(escaped) / len(completed), 3) if completed else None,
            "fastest_minutes": min((b["completion_minutes"] for b in escaped),
                                   default=None)})

    @app.errorhandler(404)
    def not_found(_err):
        return _error("route not found", 404)

    return app
