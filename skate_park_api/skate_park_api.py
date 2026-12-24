"""Skate park API: ramps, timed sessions, bookings and helmets (Flask).

A ramp (half-pipe, bowl, street course...) hosts dated sessions, each
with its own skater capacity, ticket price and a stock of rental
helmets.  A booking reserves spots for a party and optionally rents
helmets for some of them; both limits are checked in full before
anything is reserved, so an over-capacity booking is rejected with
409 and leaves the session untouched.  Cancelling a booking frees its
spots and helmets again.  ``GET /revenue`` totals confirmed bookings.

Everything is in-memory and created fresh by :func:`create_app`, which
makes the app trivial to test with Flask's test client.
"""

import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
DIFFICULTIES = ("beginner", "intermediate", "advanced")
MAX_CAPACITY = 500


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
    ramps, sessions, bookings = {}, {}, {}
    counters = {"ramp": 0, "session": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    @app.errorhandler(404)
    def not_found(_):
        return err("not found", 404)

    def session_view(session):
        confirmed = [b for b in bookings.values()
                     if b["session_id"] == session["id"]
                     and b["status"] == "confirmed"]
        booked = sum(b["skaters"] for b in confirmed)
        helmets_out = sum(b["helmets"] for b in confirmed)
        return {**session,
                "booked": booked,
                "spots_left": session["capacity"] - booked,
                "helmets_left": session["helmet_stock"] - helmets_out}

    # -- ramps -------------------------------------------------------------
    @app.post("/ramps")
    def create_ramp():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("name"), str) or not data["name"].strip():
            return err("name is required", 400)
        difficulty = data.get("difficulty", "beginner")
        if difficulty not in DIFFICULTIES:
            return err(f"difficulty must be one of {list(DIFFICULTIES)}", 400)
        capacity = data.get("capacity")
        if not _is_int(capacity) or not 1 <= capacity <= MAX_CAPACITY:
            return err(f"capacity must be an integer 1-{MAX_CAPACITY}", 400)
        if any(r["name"].lower() == data["name"].strip().lower()
               for r in ramps.values()):
            return err("ramp already exists", 409)
        counters["ramp"] += 1
        ramp = {"id": counters["ramp"], "name": data["name"].strip(),
                "difficulty": difficulty, "capacity": capacity}
        ramps[ramp["id"]] = ramp
        return jsonify(ramp), 201

    @app.get("/ramps")
    def list_ramps():
        return jsonify({"ramps": list(ramps.values())})

    @app.get("/ramps/<int:ramp_id>")
    def get_ramp(ramp_id):
        if ramp_id not in ramps:
            return err("ramp not found", 404)
        return jsonify(ramps[ramp_id])

    # -- sessions ----------------------------------------------------------
    @app.post("/sessions")
    def create_session():
        data = request.get_json(silent=True) or {}
        ramp_id = data.get("ramp_id")
        if not _is_int(ramp_id):
            return err("ramp_id is required", 400)
        if ramp_id not in ramps:
            return err("ramp not found", 404)
        if not _valid_date(data.get("date")):
            return err("date must be a valid YYYY-MM-DD date", 400)
        start_time = data.get("start_time")
        if not isinstance(start_time, str) or not TIME_RE.match(start_time):
            return err("start_time must be HH:MM (24-hour)", 400)
        duration = data.get("duration_hours", 2)
        if not _is_num(duration) or not 0 < duration <= 12:
            return err("duration_hours must be in (0, 12]", 400)
        capacity = data.get("capacity", ramps[ramp_id]["capacity"])
        if not _is_int(capacity) or capacity < 1:
            return err("capacity must be a positive integer", 400)
        if capacity > ramps[ramp_id]["capacity"]:
            return err(
                f"capacity {capacity} exceeds ramp capacity "
                f"{ramps[ramp_id]['capacity']}", 400)
        price = data.get("price_per_skater")
        if not _is_num(price) or price < 0:
            return err("price_per_skater must be a non-negative number", 400)
        helmet_stock = data.get("helmet_stock", 0)
        if not _is_int(helmet_stock) or helmet_stock < 0:
            return err("helmet_stock must be a non-negative integer", 400)
        helmet_price = data.get("helmet_price", 0)
        if not _is_num(helmet_price) or helmet_price < 0:
            return err("helmet_price must be a non-negative number", 400)
        if any(s["ramp_id"] == ramp_id and s["date"] == data["date"]
               and s["start_time"] == start_time
               for s in sessions.values()):
            return err("ramp already has a session at that date and time", 409)
        counters["session"] += 1
        session = {"id": counters["session"], "ramp_id": ramp_id,
                   "date": data["date"], "start_time": start_time,
                   "duration_hours": float(duration), "capacity": capacity,
                   "price_per_skater": round(float(price), 2),
                   "helmet_stock": helmet_stock,
                   "helmet_price": round(float(helmet_price), 2)}
        sessions[session["id"]] = session
        return jsonify(session_view(session)), 201

    @app.get("/sessions")
    def list_sessions():
        return jsonify({"sessions": [session_view(s)
                                     for s in sessions.values()]})

    @app.get("/sessions/<int:session_id>")
    def get_session(session_id):
        if session_id not in sessions:
            return err("session not found", 404)
        return jsonify(session_view(sessions[session_id]))

    # -- bookings ----------------------------------------------------------
    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        if not isinstance(data.get("customer"), str) \
                or not data["customer"].strip():
            return err("customer is required", 400)
        session_id = data.get("session_id")
        if not _is_int(session_id):
            return err("session_id is required", 400)
        if session_id not in sessions:
            return err("session not found", 404)
        skaters = data.get("skaters")
        if not _is_int(skaters) or skaters < 1:
            return err("skaters must be a positive integer", 400)
        helmets = data.get("helmets", 0)
        if not _is_int(helmets) or helmets < 0:
            return err("helmets must be a non-negative integer", 400)
        if helmets > skaters:
            return err("helmets cannot exceed the number of skaters", 400)
        view = session_view(sessions[session_id])
        if skaters > view["spots_left"]:
            return err(f"only {view['spots_left']} spots left in this "
                       "session", 409)
        if helmets > view["helmets_left"]:
            return err(f"only {view['helmets_left']} helmets left to rent",
                       409)
        session = sessions[session_id]
        total = round(skaters * session["price_per_skater"]
                      + helmets * session["helmet_price"], 2)
        counters["booking"] += 1
        booking = {"id": counters["booking"], "session_id": session_id,
                   "customer": data["customer"].strip(),
                   "skaters": skaters, "helmets": helmets,
                   "total": total, "status": "confirmed"}
        bookings[booking["id"]] = booking
        return jsonify(booking), 201

    @app.get("/bookings")
    def list_bookings():
        return jsonify({"bookings": list(bookings.values())})

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        if booking_id not in bookings:
            return err("booking not found", 404)
        return jsonify(bookings[booking_id])

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        if booking_id not in bookings:
            return err("booking not found", 404)
        booking = bookings[booking_id]
        if booking["status"] == "cancelled":
            return err("booking already cancelled", 409)
        booking["status"] = "cancelled"
        return jsonify(booking)

    # -- revenue -----------------------------------------------------------
    @app.get("/revenue")
    def revenue():
        confirmed = [b for b in bookings.values()
                     if b["status"] == "confirmed"]
        ticket_revenue = round(sum(
            b["skaters"] * sessions[b["session_id"]]["price_per_skater"]
            for b in confirmed), 2)
        helmet_revenue = round(sum(
            b["helmets"] * sessions[b["session_id"]]["helmet_price"]
            for b in confirmed), 2)
        return jsonify({
            "ramps": len(ramps),
            "sessions": len(sessions),
            "bookings": len(confirmed),
            "cancelled_bookings": len(bookings) - len(confirmed),
            "skaters": sum(b["skaters"] for b in confirmed),
            "helmets_rented": sum(b["helmets"] for b in confirmed),
            "ticket_revenue": ticket_revenue,
            "helmet_revenue": helmet_revenue,
            "revenue": round(ticket_revenue + helmet_revenue, 2),
        })

    app.add_url_rule("/summary", endpoint="summary", view_func=revenue)
    return app
