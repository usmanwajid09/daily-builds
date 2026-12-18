"""Campsite API: pitches, date-range bookings with overlap checks, revenue."""
import re
from datetime import date

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _parse_date(v):
    if not isinstance(v, str) or not DATE_RE.match(v):
        return None
    try:
        return date.fromisoformat(v)
    except ValueError:
        return None


def create_app():
    app = Flask(__name__)
    pitches, bookings = {}, {}
    counters = {"pitch": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def pitch_view(p):
        active = [b for b in bookings.values()
                  if b["pitch_id"] == p["id"] and b["status"] == "confirmed"]
        return {**p, "active_bookings": len(active),
                "nights_booked": sum(b["nights"] for b in active)}

    @app.post("/pitches")
    def create_pitch():
        data = request.get_json(silent=True) or {}
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            return err("name is required", 400)
        if any(p["name"].lower() == name.strip().lower() for p in pitches.values()):
            return err("a pitch with that name already exists", 409)
        capacity = data.get("capacity")
        if not _is_int(capacity) or not 1 <= capacity <= 50:
            return err("capacity must be 1-50", 400)
        price = data.get("price_per_night")
        if not _is_num(price) or price <= 0:
            return err("price_per_night must be positive", 400)
        counters["pitch"] += 1
        pitch = {"id": counters["pitch"], "name": name.strip(),
                 "capacity": capacity, "price_per_night": round(float(price), 2),
                 "electric_hookup": bool(data.get("electric_hookup", False))}
        pitches[pitch["id"]] = pitch
        return jsonify(pitch_view(pitch)), 201

    @app.get("/pitches")
    def list_pitches():
        items = list(pitches.values())
        min_cap = request.args.get("min_capacity", type=int)
        if min_cap is not None:
            items = [p for p in items if p["capacity"] >= min_cap]
        return jsonify({"pitches": [pitch_view(p) for p in items]})

    @app.get("/pitches/<int:pitch_id>")
    def get_pitch(pitch_id):
        pitch = pitches.get(pitch_id)
        if not pitch:
            return err("pitch not found", 404)
        return jsonify(pitch_view(pitch))

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        pitch_id = data.get("pitch_id")
        if not _is_int(pitch_id):
            return err("pitch_id must be an integer", 400)
        pitch = pitches.get(pitch_id)
        if not pitch:
            return err("pitch not found", 404)
        guest = data.get("guest")
        if not isinstance(guest, str) or not guest.strip():
            return err("guest is required", 400)
        check_in, check_out = _parse_date(data.get("check_in")), _parse_date(data.get("check_out"))
        if check_in is None or check_out is None:
            return err("check_in and check_out must be YYYY-MM-DD", 400)
        nights = (check_out - check_in).days
        if nights < 1:
            return err("check_out must be after check_in", 400)
        if nights > 90:
            return err("bookings are limited to 90 nights", 400)
        guests = data.get("guests", 1)
        if not _is_int(guests) or guests < 1:
            return err("guests must be a positive integer", 400)
        if guests > pitch["capacity"]:
            return err("guests exceed pitch capacity", 409)
        for b in bookings.values():
            if (b["pitch_id"] == pitch_id and b["status"] == "confirmed"
                    and data["check_in"] < b["check_out"]
                    and b["check_in"] < data["check_out"]):
                return err("pitch is already booked for part of that range", 409)
        counters["booking"] += 1
        booking = {"id": counters["booking"], "pitch_id": pitch_id,
                   "guest": guest.strip(), "check_in": data["check_in"],
                   "check_out": data["check_out"], "nights": nights,
                   "guests": guests,
                   "total": round(pitch["price_per_night"] * nights, 2),
                   "status": "confirmed"}
        bookings[booking["id"]] = booking
        return jsonify(booking), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        pitch_id = request.args.get("pitch_id", type=int)
        if pitch_id is not None:
            items = [b for b in items if b["pitch_id"] == pitch_id]
        items.sort(key=lambda b: (b["check_in"], b["pitch_id"]))
        return jsonify({"bookings": items})

    @app.get("/bookings/<int:booking_id>")
    def get_booking(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return err("booking not found", 404)
        return jsonify(booking)

    @app.post("/bookings/<int:booking_id>/cancel")
    def cancel_booking(booking_id):
        booking = bookings.get(booking_id)
        if not booking:
            return err("booking not found", 404)
        if booking["status"] == "cancelled":
            return err("booking already cancelled", 409)
        booking["status"] = "cancelled"
        return jsonify(booking)

    @app.get("/revenue")
    def revenue():
        confirmed = [b for b in bookings.values() if b["status"] == "confirmed"]
        by_pitch = {str(p["id"]): round(sum(b["total"] for b in confirmed
                                            if b["pitch_id"] == p["id"]), 2)
                    for p in pitches.values()}
        return jsonify({"total_revenue": round(sum(b["total"] for b in confirmed), 2),
                        "bookings": len(confirmed),
                        "nights_sold": sum(b["nights"] for b in confirmed),
                        "by_pitch": by_pitch})

    return app
