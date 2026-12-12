"""Tattoo studio API: artists, appointments, deposits.

In-memory store, fresh on every app start. An appointment reserves an
artist for a time interval on a date; overlapping bookings for the same
artist clash (409). The price is hourly_rate * duration_hours, paid down
with deposits; completing requires the balance to be settled, and
cancelling forfeits whatever deposit was paid and frees the slot.
"""
import re
from datetime import date

from flask import Flask, jsonify, request

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def _err(message, status=400):
    return jsonify({"error": message}), status


def _body():
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _valid_date(value):
    if not isinstance(value, str) or not _DATE.match(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _minutes(time):
    hours, mins = time.split(":")
    return int(hours) * 60 + int(mins)


def create_app():
    app = Flask(__name__)
    artists, appointments = {}, {}
    counters = {"artist": 0, "appointment": 0}

    def view(appt):
        return {**appt, "balance_due": round(appt["total_price"] - appt["deposit_paid"], 2)}

    @app.post("/artists")
    def create_artist():
        data = _body()
        if data is None:
            return _err("JSON object body required")
        name, style, rate = data.get("name"), data.get("style"), data.get("hourly_rate")
        if not isinstance(name, str) or not name.strip():
            return _err("name must be a non-empty string")
        if not isinstance(style, str) or not style.strip():
            return _err("style must be a non-empty string")
        if not _is_number(rate) or rate <= 0:
            return _err("hourly_rate must be a number > 0")
        if any(a["name"].lower() == name.strip().lower() for a in artists.values()):
            return _err("artist name already exists", 409)
        counters["artist"] += 1
        artist = {"id": counters["artist"], "name": name.strip(),
                  "style": style.strip(), "hourly_rate": rate}
        artists[artist["id"]] = artist
        return jsonify(artist), 201

    @app.get("/artists")
    def list_artists():
        return jsonify(list(artists.values()))

    @app.get("/artists/<int:artist_id>")
    def get_artist(artist_id):
        artist = artists.get(artist_id)
        return jsonify(artist) if artist else _err("artist not found", 404)

    @app.post("/appointments")
    def create_appointment():
        data = _body()
        if data is None:
            return _err("JSON object body required")
        customer, artist_id = data.get("customer_name"), data.get("artist_id")
        day, start = data.get("date"), data.get("start_time")
        duration, deposit = data.get("duration_hours"), data.get("deposit", 0)
        design = data.get("design", "")
        if not isinstance(customer, str) or not customer.strip():
            return _err("customer_name must be a non-empty string")
        if not _is_int(artist_id):
            return _err("artist_id must be an integer")
        if not _valid_date(day):
            return _err("date must be a valid YYYY-MM-DD date")
        if not isinstance(start, str) or not _TIME.match(start):
            return _err("start_time must be HH:MM (24-hour)")
        if not _is_number(duration) or duration <= 0 or duration > 8:
            return _err("duration_hours must be a number in (0, 8]")
        if not _is_number(deposit) or deposit < 0:
            return _err("deposit must be a number >= 0")
        if not isinstance(design, str):
            return _err("design must be a string")
        artist = artists.get(artist_id)
        if not artist:
            return _err("artist not found", 404)
        total = round(artist["hourly_rate"] * duration, 2)
        if deposit > total:
            return _err("deposit cannot exceed the total price")
        begin, end = _minutes(start), _minutes(start) + duration * 60
        if end > 24 * 60:
            return _err("appointment must end before midnight")
        for other in appointments.values():
            if (other["artist_id"] == artist_id and other["date"] == day
                    and other["status"] != "cancelled"):
                o_begin = _minutes(other["start_time"])
                o_end = o_begin + other["duration_hours"] * 60
                if begin < o_end and o_begin < end:
                    return _err("artist already booked for that time", 409)
        counters["appointment"] += 1
        appt = {"id": counters["appointment"], "customer_name": customer.strip(),
                "artist_id": artist_id, "date": day, "start_time": start,
                "duration_hours": duration, "design": design.strip(),
                "total_price": total, "deposit_paid": deposit, "status": "booked"}
        appointments[appt["id"]] = appt
        return jsonify(view(appt)), 201

    @app.get("/appointments")
    def list_appointments():
        status, day = request.args.get("status"), request.args.get("date")
        artist_id = request.args.get("artist_id")
        if status is not None and status not in ("booked", "completed", "cancelled"):
            return _err("status must be booked, completed or cancelled")
        if day is not None and not _valid_date(day):
            return _err("date must be a valid YYYY-MM-DD date")
        if artist_id is not None and not artist_id.isdigit():
            return _err("artist_id must be an integer")
        return jsonify([view(a) for a in appointments.values()
                        if (status is None or a["status"] == status)
                        and (day is None or a["date"] == day)
                        and (artist_id is None or a["artist_id"] == int(artist_id))])

    @app.get("/appointments/<int:appt_id>")
    def get_appointment(appt_id):
        appt = appointments.get(appt_id)
        return jsonify(view(appt)) if appt else _err("appointment not found", 404)

    @app.post("/appointments/<int:appt_id>/deposit")
    def add_deposit(appt_id):
        appt = appointments.get(appt_id)
        if not appt:
            return _err("appointment not found", 404)
        data = _body() or {}
        amount = data.get("amount")
        if not _is_number(amount) or amount <= 0:
            return _err("amount must be a number > 0")
        if appt["status"] != "booked":
            return _err(f"cannot take a deposit for a {appt['status']} appointment", 409)
        if appt["deposit_paid"] + amount > appt["total_price"]:
            return _err("payment exceeds the balance due", 409)
        appt["deposit_paid"] = round(appt["deposit_paid"] + amount, 2)
        return jsonify(view(appt))

    @app.post("/appointments/<int:appt_id>/complete")
    def complete(appt_id):
        appt = appointments.get(appt_id)
        if not appt:
            return _err("appointment not found", 404)
        if appt["status"] != "booked":
            return _err(f"cannot complete a {appt['status']} appointment", 409)
        if appt["deposit_paid"] < appt["total_price"]:
            return _err("balance must be paid in full before completing", 409)
        appt["status"] = "completed"
        return jsonify(view(appt))

    @app.post("/appointments/<int:appt_id>/cancel")
    def cancel(appt_id):
        appt = appointments.get(appt_id)
        if not appt:
            return _err("appointment not found", 404)
        if appt["status"] != "booked":
            return _err(f"cannot cancel a {appt['status']} appointment", 409)
        appt["status"] = "cancelled"
        appt["deposit_forfeited"] = appt["deposit_paid"]
        return jsonify(view(appt))

    @app.get("/revenue")
    def revenue():
        completed = [a for a in appointments.values() if a["status"] == "completed"]
        return jsonify({"completed_appointments": len(completed),
                        "total_revenue": round(sum(a["total_price"] for a in completed), 2),
                        "deposits_forfeited": round(sum(
                            a.get("deposit_forfeited", 0) for a in appointments.values()), 2)})

    return app
