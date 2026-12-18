"""Golf course API: tee-time slots, party bookings, green fees, revenue."""
import re

from flask import Flask, jsonify, request

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def create_app():
    app = Flask(__name__)
    tee_times, bookings = {}, {}
    counters = {"tee_time": 0, "booking": 0}

    def err(msg, code):
        return jsonify({"error": msg}), code

    def tee_view(t):
        active = [b for b in bookings.values()
                  if b["tee_time_id"] == t["id"] and b["status"] == "confirmed"]
        return {**t, "booked": bool(active),
                "party_size": active[0]["party_size"] if active else 0}

    @app.post("/tee-times")
    def create_tee_time():
        data = request.get_json(silent=True) or {}
        date = data.get("date")
        if not isinstance(date, str) or not DATE_RE.match(date):
            return err("date must be YYYY-MM-DD", 400)
        start_time = data.get("start_time")
        if not isinstance(start_time, str) or not TIME_RE.match(start_time):
            return err("start_time must be HH:MM (24h)", 400)
        holes = data.get("holes", 18)
        if holes not in (9, 18) or not _is_int(holes):
            return err("holes must be 9 or 18", 400)
        fee = data.get("green_fee")
        if not _is_num(fee) or fee <= 0:
            return err("green_fee must be positive", 400)
        for t in tee_times.values():
            if t["date"] == date and t["start_time"] == start_time and t["status"] == "scheduled":
                return err("a tee time already exists at that time", 409)
        counters["tee_time"] += 1
        tee = {"id": counters["tee_time"], "date": date, "start_time": start_time,
               "holes": holes, "green_fee": round(float(fee), 2),
               "status": "scheduled"}
        tee_times[tee["id"]] = tee
        return jsonify(tee_view(tee)), 201

    @app.get("/tee-times")
    def list_tee_times():
        items = list(tee_times.values())
        date = request.args.get("date")
        if date:
            items = [t for t in items if t["date"] == date]
        if request.args.get("available") == "true":
            items = [t for t in items if not tee_view(t)["booked"]
                     and t["status"] == "scheduled"]
        items.sort(key=lambda t: (t["date"], t["start_time"]))
        return jsonify({"tee_times": [tee_view(t) for t in items]})

    @app.get("/tee-times/<int:tee_id>")
    def get_tee_time(tee_id):
        tee = tee_times.get(tee_id)
        if not tee:
            return err("tee time not found", 404)
        return jsonify(tee_view(tee))

    @app.post("/tee-times/<int:tee_id>/cancel")
    def cancel_tee_time(tee_id):
        tee = tee_times.get(tee_id)
        if not tee:
            return err("tee time not found", 404)
        if tee["status"] == "cancelled":
            return err("tee time already cancelled", 409)
        tee["status"] = "cancelled"
        for b in bookings.values():
            if b["tee_time_id"] == tee_id and b["status"] == "confirmed":
                b["status"] = "cancelled"
        return jsonify(tee_view(tee))

    @app.post("/bookings")
    def create_booking():
        data = request.get_json(silent=True) or {}
        tee_id = data.get("tee_time_id")
        if not _is_int(tee_id):
            return err("tee_time_id must be an integer", 400)
        tee = tee_times.get(tee_id)
        if not tee:
            return err("tee time not found", 404)
        if tee["status"] != "scheduled":
            return err("tee time is cancelled", 409)
        player = data.get("player")
        if not isinstance(player, str) or not player.strip():
            return err("player is required", 400)
        party = data.get("party_size")
        if not _is_int(party) or not 1 <= party <= 4:
            return err("party_size must be 1-4", 400)
        if tee_view(tee)["booked"]:
            return err("tee time is already booked", 409)
        counters["booking"] += 1
        booking = {"id": counters["booking"], "tee_time_id": tee_id,
                   "player": player.strip(), "party_size": party,
                   "date": tee["date"], "start_time": tee["start_time"],
                   "green_fee_each": tee["green_fee"],
                   "total": round(tee["green_fee"] * party, 2),
                   "status": "confirmed"}
        bookings[booking["id"]] = booking
        return jsonify(booking), 201

    @app.get("/bookings")
    def list_bookings():
        items = list(bookings.values())
        date = request.args.get("date")
        if date:
            items = [b for b in items if b["date"] == date]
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
        date = request.args.get("date")
        if date:
            day = [b for b in confirmed if b["date"] == date]
            return jsonify({"date": date,
                            "total_revenue": round(sum(b["total"] for b in day), 2),
                            "bookings": len(day),
                            "players": sum(b["party_size"] for b in day)})
        by_date = {}
        for b in confirmed:
            by_date[b["date"]] = round(by_date.get(b["date"], 0) + b["total"], 2)
        return jsonify({"total_revenue": round(sum(b["total"] for b in confirmed), 2),
                        "bookings": len(confirmed),
                        "players": sum(b["party_size"] for b in confirmed),
                        "by_date": by_date})

    return app
